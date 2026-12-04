"""Tests of grids that move the nodes (muFFTTO.grids): the operators of a discretization on x = X + d(X).

* patch test: a homogeneous material reproduces an affine field exactly on every valid grid (the right-hand side
  vanishes to round-off and the homogenized tangent is the material), for triangles, Q1, Q2 and hexahedra;
* the physical weights integrate the cell, sum w_q J = |Y|;
* laminate on a graded grid: the exact effective conductivity of the layers with their physical widths;
* K u of the adapted grid equals K u of the regular grid with the pulled-back tangent C~ = J F^-1 C F^-T;
* the system matrix is symmetric with the constants in its null space, the Jacobi diagonal is its diagonal, the
  Green preconditioner is that of the regular grid;
* set_grid_deformation: a new adapted grid is the regular grid, the grid can be moved again (and back), invalid
  grids leave the grid unchanged; the interface-fitted grids of grid_adaptation end to end;
* finite strain (Neo-Hookean, first Piola-Kirchhoff stress): patch test, the tangent is the derivative of the
  residual, Newton on the interface-fitted grid;
* coordinates, two discretizations on one grid and unsupported operators;
* preconditioners: Green, Jacobi, Green-Jacobi, Dual and the multigrid solve the cell problem on an interface-fitted
  grid; the dual and the multigrid of a new adapted grid are those of the regular grid; the pulled-back compliance
  inverts the pulled-back tangent; the multigrid's fine operator is the physical K and its cycle is SPD;
* CPU = GPU and serial = 2 MPI ranks (also the multigrid with its coarse levels agglomerated on rank 0).
"""
import json
import os
import subprocess
import sys
import warnings

import numpy as np
import pytest
from mpi4py import MPI

from muFFTTO import domain, grid_adaptation, grids, material_models, preconditioners, solvers, solvers_nonlinear
from muFFTTO.material_data import ScaledMaterial
from muFFTTO.tensor_operations import to_host

try:
    import cupy
    cupy.cuda.runtime.getDeviceCount()
    HAS_GPU = True
except Exception:  # no cupy or no GPU
    HAS_GPU = False

ELEMENTS = [('linear_triangles', (8, 6)),
            ('bilinear_rectangle', (8, 6)),
            ('biquadratic_rectangle', (6, 4)),
            ('trilinear_hexahedron', (4, 4, 6))]
SIZES = [1.0, 0.8, 1.2]


def smooth_map(domain_size, strength=0.5, seed=0):
    """A random smooth periodic map x = phi(X): X plus three random Fourier modes, scaled such that
    |grad d| <= strength (< 1, so that J > 0)."""
    rng = np.random.default_rng(seed)
    L = np.asarray(domain_size, float)
    dim = len(L)
    modes = [(rng.integers(-2, 3, dim), rng.normal(size=dim), rng.uniform(0, 2 * np.pi)) for _ in range(3)]
    # d_i = A L_i sum_m a_mi sin(2 pi k_m . X / L + p_m):  |d d_i / d X_j| <= A L_i sum_m |a_mi| 2 pi |k_mj| / L_j
    bound = np.array([[L[i] * sum(abs(a[i]) * 2 * np.pi * abs(k[j]) / L[j] for k, a, _ in modes)
                       for j in range(dim)] for i in range(dim)])
    amplitude = strength / np.linalg.norm(bound)

    def phi(X):
        shape = (dim,) + (1,) * (X.ndim - 1)
        d = 0.0
        for k, a, p in modes:
            d = d + a.reshape(shape) * np.sin(2 * np.pi * sum(k[i] * X[i] / L[i] for i in range(dim)) + p)
        return X + amplitude * L.reshape(shape) * d
    return phi


def graded_in_x(domain_size, beta=0.6):
    """x = X + beta L / (2 pi) sin(2 pi X / L), y = Y: rectangles of different widths, straight grid lines."""
    L = domain_size[0]

    def phi(X):
        x = np.array(X, dtype=float, copy=True)
        x[0] += beta * L / (2 * np.pi) * np.sin(2 * np.pi * X[0] / L)
        return x
    return phi


def voxelwise_affine_map(nb_pixels, a=0.15):
    """x = phi(X) with every voxel a parallelepiped (F constant in a voxel): every component of d is a sum of
    zigzags in one coordinate -- 0 on the even and a h on the odd vertex planes (even nb_pixels)."""
    def phi(X):
        h = np.asarray(SIZES) / np.asarray(nb_pixels)
        I, J, K = np.indices(nb_pixels) % 2
        x = np.array(X, dtype=float, copy=True)
        x[0] += a * (h[1] * J + 0.5 * h[2] * K)
        x[1] += a * (h[0] * I - 0.7 * h[1] * J)
        x[2] += a * (0.6 * h[0] * I + h[2] * K)
        return x
    return phi


def isotropic(dim, lam=1.3, mu=0.7):
    eye = np.eye(dim)
    return (lam * np.einsum('ij,kl->ijkl', eye, eye)
            + mu * (np.einsum('ik,jl->ijkl', eye, eye) + np.einsum('il,jk->ijkl', eye, eye)))


def make(problem, element, nb_pixels, grid='regular', device='cpu', **kwargs):
    cell = domain.PeriodicUnitCell(domain_size=SIZES[:len(nb_pixels)], problem_type=problem)
    return domain.Discretization(cell, nb_of_pixels_global=nb_pixels, element_type=element, grid=grid,
                                 device=device, **kwargs)


def make_mapped(problem, element, nb_pixels, phi, **kwargs):
    """A discretization on an adapted grid with the vertices at x = phi(X)."""
    disc = make(problem, element, nb_pixels, grid='adapted', **kwargs)
    disc.grid.set_grid_deformation(phi(disc.grid.regular_vertex_coordinates()))
    return disc


def random_material(disc, seed=1):
    """A random material field: isotropic per quadrature point (elasticity) or SPD matrices (conductivity)."""
    rng = np.random.default_rng(seed)
    dim = disc.domain_dimension
    C = disc.get_material_data_size_field_mugrid(name='C')
    xp = cupy if disc.device == 'gpu' else np
    if disc.cell.problem_type == 'elasticity':
        lam = rng.uniform(0.5, 2.0, size=C.s.shape[4:])
        mu = rng.uniform(0.5, 2.0, size=C.s.shape[4:])
        eye = np.eye(dim)
        C.s[...] = xp.asarray(np.einsum('ij,kl->ijkl', eye, eye)[(...,) + (None,) * (dim + 1)] * lam
                              + (np.einsum('ik,jl->ijkl', eye, eye) + np.einsum('il,jk->ijkl', eye, eye))[
                                  (...,) + (None,) * (dim + 1)] * mu)
    else:
        a = rng.uniform(0.5, 2.0, size=C.s.shape[2:])
        v = rng.normal(size=(dim,) + C.s.shape[2:])
        C.s[...] = xp.asarray(np.eye(dim)[(...,) + (None,) * (dim + 1)] * a + 0.3 * np.einsum('i...,j...->ij...', v, v))
    return C


def homogeneous_material(disc, C_ij):
    C = disc.get_material_data_size_field_mugrid(name='C_homogeneous')
    xp = cupy if disc.device == 'gpu' else np
    C.s[...] = xp.asarray(C_ij[(...,) + (None,) * (disc.domain_dimension + 1)])
    return C


def effective_tangent(disc, C, C_ref, formulation, tol=1e-10):
    """Columns <sigma> for the unit macro gradients (CG with the Green preconditioner)."""
    dim = disc.domain_dimension
    E = disc.get_gradient_size_field(name='E')
    rhs = disc.get_unknown_size_field(name='rhs')
    u = disc.get_unknown_size_field(name='u')
    green = preconditioners.Green(disc, C_ref, formulation=formulation, name='green')

    def hessp(v, Kv):
        disc.apply_system_matrix_mugrid(C, v, Kv, formulation=formulation)

    rows = E.s.shape[0]
    C_eff = np.zeros((rows, dim, rows, dim))
    for k in range(rows):
        for m in range(dim):
            E_kl = np.zeros((rows, dim))
            E_kl[k, m] = 1.0
            disc.get_macro_gradient_field_mugrid(E_kl, E)
            disc.get_rhs_mugrid(C, E, rhs)
            u.s[...] = 0.0
            solvers.conjugate_gradients(disc.communicator, disc.field_collection, hessp, rhs, u, green.apply,
                                        tol=tol)
            C_eff[:, :, k, m] = disc.get_homogenized_stress_mugrid(C, u, E, formulation=formulation)
    return C_eff


# ---------------------------------------------------------------------------
# patch test and weights
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('element, nb_pixels', ELEMENTS + [('trilinear_hexahedron_1Q_hg', (4, 4, 6))])
@pytest.mark.parametrize('problem', ['elasticity', 'conductivity'])
def test_patch_test_on_smooth_grid(problem, element, nb_pixels):
    """Homogeneous material on a curved grid: u = E.x is exact, so the right-hand side vanishes and <sigma> = C:E.
    The one-point hexahedron passes it on parallelepiped voxels (its one-point rule is exact there)."""
    dim = len(nb_pixels)
    phi = voxelwise_affine_map(nb_pixels) if element.startswith('trilinear_hexahedron_1Q') else smooth_map(SIZES[:dim])
    disc = make_mapped(problem, element, nb_pixels, phi)
    assert disc.grid.is_adapted and 0 < disc.grid.min_J < 1 < disc.grid.max_J
    anisotropic = np.array([[1.5, 0.3, 0.1], [0.3, 0.8, 0.2], [0.1, 0.2, 1.1]])[:dim, :dim]
    C_ij = isotropic(dim) if problem == 'elasticity' else anisotropic
    C = homogeneous_material(disc, C_ij)
    E = disc.get_gradient_size_field(name='E')
    E_ij = np.random.default_rng(2).normal(size=E.s.shape[:2])
    formulation = None
    if problem == 'elasticity':
        E_ij = 0.5 * (E_ij + E_ij.T)
        formulation = 'small_strain'
    disc.get_macro_gradient_field_mugrid(E_ij, E)
    rhs = disc.get_unknown_size_field(name='rhs')
    disc.get_rhs_mugrid(C, E, rhs)
    assert np.max(np.abs(rhs.s)) < 1e-14 * np.max(np.abs(C_ij))

    u = disc.get_unknown_size_field(name='u')
    u.s[...] = 0.0
    stress = disc.get_homogenized_stress_mugrid(C, u, E, formulation=formulation)
    expected = (np.einsum('ijkl,kl->ij', C_ij, E_ij) if problem == 'elasticity'
                else np.einsum('ij,uj->ui', C_ij, E_ij))
    np.testing.assert_allclose(stress, expected, atol=1e-14 * np.max(np.abs(expected)) * 10)
    energy = disc.get_homogenized_energy_mugrid(C, u, E, formulation=formulation)
    assert energy == pytest.approx(np.sum(expected * E_ij), rel=1e-13)


@pytest.mark.parametrize('element, nb_pixels', ELEMENTS)
def test_physical_weights_integrate_the_cell(element, nb_pixels):
    dim = len(nb_pixels)
    disc = make_mapped('conductivity', element, nb_pixels, smooth_map(SIZES[:dim], seed=3))
    ones = disc.get_temperature_gradient_size_field(name='ones')
    ones.s[...] = 1.0
    volume = disc.integrate_over_cell_mugrid(ones)
    assert volume[0, 0] == pytest.approx(np.prod(SIZES[:dim]), rel=1e-14)
    # the numpy variant and the N^T W route (sum of the nodal values of N^T W 1) agree
    assert disc.integrate_over_cell(np.ones(ones.s.shape))[0, 0] == pytest.approx(np.prod(SIZES[:dim]), rel=1e-14)
    f = disc.get_quad_field_scalar(name='f')
    f.s[...] = 1.0
    nodal = disc.get_scalar_field(name='nodal')
    disc.apply_N_transposed_operator_mugrid(f, nodal, apply_weights=True)
    assert np.sum(nodal.s) == pytest.approx(np.prod(SIZES[:dim]), rel=1e-14)


# ---------------------------------------------------------------------------
# exact solution: laminate on a graded grid
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('element, nb_pixels', [('bilinear_rectangle', (8, 4)), ('linear_triangles', (8, 4)),
                                                ('biquadratic_rectangle', (6, 2))])
def test_laminate_on_graded_grid_is_exact(element, nb_pixels):
    """Layers of one pixel column each, with the physical widths of the graded grid: A_xx is the harmonic mean,
    A_yy the arithmetic mean (weighted by the physical widths); FE reproduce the laminate solution exactly."""
    phi = graded_in_x(SIZES)
    disc = make_mapped('conductivity', element, nb_pixels, phi)
    rng = np.random.default_rng(4)
    a = rng.uniform(1.0, 10.0, size=nb_pixels[0])                       # conductivity of every pixel column
    C = disc.get_material_data_size_field_mugrid(name='C')
    column = np.asarray(disc.fft.icoords)[0]                            # global x index of the local pixels
    C.s[...] = np.eye(2)[:, :, None, None, None] * a[column][None, None, None]
    L = SIZES[0]
    X = np.arange(nb_pixels[0] + 1) * L / nb_pixels[0]
    width = np.diff(phi(np.stack([X, np.zeros_like(X)]))[0])            # physical widths of the columns
    assert np.sum(width) == pytest.approx(L)
    A_eff = effective_tangent(disc, C, np.eye(2), None, tol=1e-12)[0, :, 0, :]
    np.testing.assert_allclose(A_eff, np.diag([L / np.sum(width / a), np.sum(width * a) / L]), rtol=1e-9,
                               atol=1e-10)


# ---------------------------------------------------------------------------
# the operator: pulled-back tangent, symmetry, diagonal, Green
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('element, nb_pixels', ELEMENTS)
@pytest.mark.parametrize('problem', ['elasticity', 'conductivity'])
def test_system_matrix_equals_regular_grid_with_pulled_back_tangent(problem, element, nb_pixels):
    """K u = B^T W [J (C : (B u F^-1)) F^-T] = B^T W C~ B u with C~ = J F^-1 C F^-T (the C~ route of the
    dual-preconditioner study)."""
    dim = len(nb_pixels)
    disc = make_mapped(problem, element, nb_pixels, smooth_map(SIZES[:dim], seed=5))
    C = random_material(disc)
    formulation = 'small_strain' if problem == 'elasticity' else None
    u = disc.get_unknown_size_field(name='u')
    u.s[...] = np.random.default_rng(6).normal(size=u.s.shape)
    Ku = disc.get_unknown_size_field(name='Ku')
    disc.apply_system_matrix_mugrid(C, u, Ku, formulation=formulation)

    C_tilde = disc.grid.pull_back_tangent(C)
    Ku_tilde = disc.get_unknown_size_field(name='Ku_tilde')
    with disc.regular_grid():
        assert not disc.grid.is_adapted
        disc.apply_system_matrix_mugrid(C_tilde, u, Ku_tilde, formulation=None)   # C~ is not minor symmetric
    assert disc.grid.is_adapted
    np.testing.assert_allclose(Ku.s, Ku_tilde.s, rtol=0, atol=1e-13 * np.max(np.abs(Ku.s)))


@pytest.mark.parametrize('element, nb_pixels', [('bilinear_rectangle', (8, 6)), ('trilinear_hexahedron', (4, 4, 6))])
def test_explicit_stress_operators_and_stress_field(element, nb_pixels):
    """The operators with an explicit constitutive law (Newton solvers) and the stress field see the grid as the
    material operators do: K u, the right-hand side and <sigma> agree, and the integral of the stress field with
    the physical weights is the homogenized stress."""
    dim = len(nb_pixels)
    disc = make_mapped('elasticity', element, nb_pixels, smooth_map(SIZES[:dim], seed=11))
    C = random_material(disc)

    def constitutive(gradient, stress):                  # sigma = C : grad u (in place allowed)
        stress.s[...] = np.einsum('ijkl...,kl...->ij...', C.s, gradient.s)

    u = disc.get_unknown_size_field(name='u')
    u.s[...] = np.random.default_rng(12).normal(size=u.s.shape)
    Ku = disc.get_unknown_size_field(name='Ku')
    Ku_explicit = disc.get_unknown_size_field(name='Ku_explicit')
    disc.apply_system_matrix_mugrid(C, u, Ku, formulation='small_strain')
    disc.apply_system_matrix_mugrid_explicit_stress(constitutive, u, Ku_explicit, formulation='small_strain')
    np.testing.assert_allclose(Ku_explicit.s, Ku.s, rtol=0, atol=1e-13 * np.max(np.abs(Ku.s)))

    E = disc.get_gradient_size_field(name='E')
    E_ij = np.array([[0.3, 0.1, 0.0], [0.1, -0.2, 0.05], [0.0, 0.05, 0.1]])[:dim, :dim]
    disc.get_macro_gradient_field_mugrid(E_ij, E)
    rhs = disc.get_unknown_size_field(name='rhs')
    disc.get_rhs_mugrid(C, E, rhs)
    rhs_explicit = disc.get_unknown_size_field(name='rhs_explicit')
    disc.get_rhs_explicit_stress_mugrid(constitutive, E, rhs_explicit)          # -B^T W sigma(E)
    np.testing.assert_allclose(rhs_explicit.s, rhs.s, rtol=0, atol=1e-13 * np.max(np.abs(rhs.s)))

    stress = disc.get_homogenized_stress_mugrid(C, u, E, formulation='small_strain')
    stress_explicit = disc.get_homogenized_stress_mugrid_explicit_stress(constitutive, u, E, formulation='small_strain')
    np.testing.assert_allclose(stress_explicit, stress, rtol=1e-13, atol=1e-13 * np.max(np.abs(stress)))
    stress_field = disc.get_gradient_size_field(name='stress_field')
    disc.get_stress_field_mugrid(C, u, E, stress_field, formulation='small_strain')
    integral = disc.integrate_over_cell_mugrid(stress_field) / np.prod(SIZES[:dim])
    np.testing.assert_allclose(integral, stress, rtol=1e-13, atol=1e-13 * np.max(np.abs(stress)))


@pytest.mark.parametrize('element, nb_pixels', [('linear_triangles', (4, 4)), ('bilinear_rectangle', (4, 4)),
                                                ('biquadratic_rectangle', (2, 2)),
                                                ('trilinear_hexahedron_1Q_hg', (4, 4, 4))])
@pytest.mark.parametrize('problem', ['elasticity', 'conductivity'])
def test_system_matrix_is_symmetric_with_constant_null_space(problem, element, nb_pixels):
    disc = make_mapped(problem, element, nb_pixels, smooth_map(SIZES[:len(nb_pixels)], strength=0.6, seed=7))
    C = random_material(disc)
    formulation = 'small_strain' if problem == 'elasticity' else None
    K = disc.get_system_matrix_mugrid(C, formulation=formulation)
    scale = np.max(np.abs(K))
    np.testing.assert_allclose(K, K.T, rtol=0, atol=1e-13 * scale)
    nb_components = disc.cell.unknown_shape[0]
    translations = np.kron(np.eye(nb_components), np.ones(K.shape[0] // nb_components))   # dof order [f, n, x, y]
    assert np.max(np.abs(K @ translations.T)) < 1e-13 * scale
    assert np.linalg.eigvalsh(K)[nb_components] > 1e-8 * scale     # only the translations are in the null space

    # the Jacobi preconditioner holds 1 / sqrt(diag K) of the physical K
    jacobi = disc.get_preconditioner_Jacobi_mugrid(material_data_field_ijklqxyz=C, formulation=formulation)
    np.testing.assert_allclose(jacobi.s.ravel(), 1 / np.sqrt(np.diag(K)), rtol=1e-12)


@pytest.mark.parametrize('element, nb_pixels', [('bilinear_rectangle', (8, 6)), ('biquadratic_rectangle', (6, 4))])
def test_green_preconditioner_is_that_of_the_regular_grid(element, nb_pixels):
    C_ref = isotropic(2)
    adapted = make_mapped('elasticity', element, nb_pixels, smooth_map(SIZES[:2]))
    regular = make('elasticity', element, nb_pixels)
    r_values = np.random.default_rng(8).normal(size=adapted.get_unknown_size_field(name='r').s.shape)
    results = []
    for disc in (adapted, regular):
        r = disc.get_unknown_size_field(name='r')
        r.s[...] = r_values
        z = disc.get_unknown_size_field(name='z')
        preconditioners.Green(disc, C_ref, formulation='small_strain', name='green').apply(r, z)
        results.append(z.s.copy())
    np.testing.assert_array_equal(results[0], results[1])


def test_green_jacobi_converges_on_adapted_grid():
    """CG with Green-Jacobi (diagonal of the physical K) solves the problem on a strongly graded grid."""
    nb_pixels = (16, 16)
    disc = make_mapped('elasticity', 'bilinear_rectangle', nb_pixels, graded_in_x(SIZES, beta=0.8))
    C = random_material(disc)
    E = disc.get_gradient_size_field(name='E')
    disc.get_macro_gradient_field_mugrid(np.array([[1.0, 0.2], [0.2, -0.5]]), E)
    rhs = disc.get_unknown_size_field(name='rhs')
    disc.get_rhs_mugrid(C, E, rhs)
    u = disc.get_unknown_size_field(name='u')
    M = preconditioners.GreenJacobi(disc, preconditioners.isotropic_identity(2), C, formulation='small_strain')

    def hessp(v, Kv):
        disc.apply_system_matrix_mugrid(C, v, Kv, formulation='small_strain')

    _, info = solvers.conjugate_gradients(disc.communicator, disc.field_collection, hessp, rhs, u, M.apply,
                                          tol=1e-8)
    assert info['converged']
    residual = disc.get_unknown_size_field(name='residual')
    hessp(u, residual)
    assert np.max(np.abs(residual.s - rhs.s)) < 1e-6 * np.max(np.abs(rhs.s))


# ---------------------------------------------------------------------------
# set_grid_deformation and the interface-fitted grids
# ---------------------------------------------------------------------------
def system_matrix_times_random_vector(disc, seed=13):
    C = random_material(disc)
    u = disc.get_unknown_size_field(name='u')
    u.s[...] = np.random.default_rng(seed).normal(size=u.s.shape)
    Ku = disc.get_unknown_size_field(name='Ku')
    disc.apply_system_matrix_mugrid(C, u, Ku, formulation='small_strain')
    return Ku.s.copy()


def test_grid_argument_and_new_adapted_grid():
    """grid='adapted' starts as the regular grid (the same K u, bit for bit); unknown grids and moving the nodes of
    a regular grid raise."""
    regular = make('elasticity', 'bilinear_rectangle', (8, 6))
    adapted = make('elasticity', 'bilinear_rectangle', (8, 6), grid='adapted')
    assert isinstance(regular.grid, grids.RegularGrid) and isinstance(adapted.grid, grids.AdaptedGrid)
    assert adapted.grid.min_J == adapted.grid.max_J == 1.0 and adapted.grid.phase is None
    np.testing.assert_array_equal(system_matrix_times_random_vector(adapted),
                                  system_matrix_times_random_vector(regular))
    with pytest.raises(ValueError, match='Unknown grid'):
        make('elasticity', 'bilinear_rectangle', (8, 6), grid='curved')
    with pytest.raises(ValueError, match="grid='adapted'"):
        regular.grid.set_grid_deformation(adapted.grid.regular_vertex_coordinates())


def test_grid_can_be_moved_again():
    """set_grid_deformation a second time gives the grid of a new discretization with that deformation, bit for
    bit; moving the vertices back to X gives the regular grid."""
    phi_1, phi_2 = smooth_map(SIZES[:2], seed=1), smooth_map(SIZES[:2], seed=2)
    disc = make_mapped('elasticity', 'bilinear_rectangle', (8, 6), phi_1)
    J_1 = disc.grid.J.s.copy()
    X = disc.grid.regular_vertex_coordinates()
    disc.grid.set_grid_deformation(phi_2(X))
    fresh = make_mapped('elasticity', 'bilinear_rectangle', (8, 6), phi_2)
    assert not np.array_equal(disc.grid.J.s, J_1)
    for name in ('displacement', 'F_inv', 'J'):
        np.testing.assert_array_equal(getattr(disc.grid, name).s, getattr(fresh.grid, name).s)
    np.testing.assert_array_equal(system_matrix_times_random_vector(disc), system_matrix_times_random_vector(fresh))

    disc.grid.set_grid_deformation(X)
    regular = make('elasticity', 'bilinear_rectangle', (8, 6))
    assert disc.grid.min_J == disc.grid.max_J == 1.0
    np.testing.assert_array_equal(system_matrix_times_random_vector(disc),
                                  system_matrix_times_random_vector(regular))


@pytest.mark.parametrize('method', [grid_adaptation.zecevic, grid_adaptation.snap])
def test_interface_fitted_grid_end_to_end(method):
    """An adaptation method of grid_adaptation gives the vertex coordinates and the phase: valid grid, a phase per
    pixel, the effective conductivity within the bounds of the physical phase fractions."""
    nb_pixels = (16, 16)
    disc = make('conductivity', 'bilinear_rectangle', nb_pixels, grid='adapted')
    x, phase = method(disc, geometry='circle_inclusion', verbose=False)
    assert x.shape == (2, *nb_pixels) and phase.shape == nb_pixels
    disc.grid.set_grid_deformation(x, phase=phase)
    assert disc.grid.min_J > 0.0
    phase = disc.grid.phase
    assert phase.shape == tuple(disc.nb_of_pixels)
    assert set(np.unique(phase)) == {0.0, 1.0}

    a = np.where(phase == 1, 10.0, 1.0)                                  # one conductivity per pixel
    C = disc.get_material_data_size_field_mugrid(name='C')
    C.s[...] = np.eye(2)[:, :, None, None, None] * a[None, None, None]
    area = disc.get_quad_field_scalar(name='area')                         # physical area of the phase-1 pixels
    area.s[...] = (phase == 1)[None, None, None]
    fraction = disc.integrate_over_cell_mugrid(area)[0, 0] / np.prod(SIZES[:2])
    assert 0.0 < fraction < 1.0
    A_eff = effective_tangent(disc, C, np.eye(2), None)[0, :, 0, :]
    np.testing.assert_allclose(A_eff, A_eff.T, atol=1e-8)
    eigenvalues = np.linalg.eigvalsh(A_eff)
    assert eigenvalues.min() > 1 / (fraction / 10.0 + (1 - fraction) / 1.0)       # Reuss
    assert eigenvalues.max() < fraction * 10.0 + (1 - fraction) * 1.0               # Voigt


# ---------------------------------------------------------------------------
# finite strain: Neo-Hookean, first Piola-Kirchhoff stress P, full gradient
# ---------------------------------------------------------------------------
H_FINITE = np.array([[0.2, 0.1], [-0.05, -0.15]])          # macroscopic displacement gradient, F = I + H


def neo_hookean(disc, lam, mu):
    """Neo-Hookean material with the Lame parameters lam, mu: scalars or one value per pixel [x, y]."""
    fields = []
    for name, value in (('lam', lam), ('mu', mu)):
        field = disc.get_quad_field_scalar(name=f'neo_hookean_{name}')
        field.s[...] = np.asarray(value, dtype=float)        # broadcast over the quadrature points
        fields.append(field)
    return material_models.NeoHookean(disc, *fields)


def neo_hookean_stress(F, lam, mu):
    F_inv_T = np.linalg.inv(F).T
    return lam * np.log(np.linalg.det(F)) * F_inv_T + mu * (F - F_inv_T)


@pytest.mark.parametrize('element', ['linear_triangles', 'bilinear_rectangle'])
def test_finite_strain_patch_test(element):
    """Homogeneous Neo-Hookean material on a curved grid: F = I + H is exact (the residual vanishes to round-off)
    and <P> = P(I + H)."""
    disc = make_mapped('elasticity', element, (8, 6), smooth_map(SIZES[:2]))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        results = solvers_nonlinear.solve_finite_strain_newton_cg(disc, neo_hookean(disc, 2.0, 1.0), H_FINITE,
                                                                  verbose=False)
    assert results['newton_residuals_per_increment'][0][0] < 1e-14
    F = np.eye(2) + H_FINITE
    F_field = results['total_strain_field'].s
    np.testing.assert_allclose(F_field, np.broadcast_to(F[:, :, None, None, None], F_field.shape), rtol=0, atol=1e-14)
    P_mean = disc.integrate_over_cell_mugrid(results['stress_field']) / np.prod(SIZES[:2])
    np.testing.assert_allclose(P_mean, neo_hookean_stress(F, 2.0, 1.0), rtol=0, atol=1e-14)


def test_finite_strain_tangent_is_the_derivative_of_the_residual():
    """On an adapted grid, K(u) v with the Neo-Hookean tangent is the derivative of the residual
    r(u) = B_x^T W_x P(I + H + grad_x u) (central differences, error O(eps^2))."""
    nb_pixels = (8, 6)
    disc = make_mapped('elasticity', 'bilinear_rectangle', nb_pixels, smooth_map(SIZES[:2], seed=3))
    rng = np.random.default_rng(14)
    material = neo_hookean(disc, rng.uniform(0.5, 3.0, nb_pixels), rng.uniform(0.5, 2.0, nb_pixels))
    E = disc.get_gradient_size_field(name='E')
    disc.get_macro_gradient_field_mugrid(H_FINITE, E)
    F, P = disc.get_gradient_size_field(name='F'), disc.get_gradient_size_field(name='P')
    r = disc.get_unknown_size_field(name='r')

    def residual(u):
        disc.apply_gradient_operator_mugrid(u, F)
        F.s[...] += E.s + np.eye(2)[:, :, None, None, None]
        material.get_stress(F, P)
        disc.apply_gradient_transposed_operator_mugrid(P, r, apply_weights=True)
        return r.s.copy()

    u, v, w = (disc.get_unknown_size_field(name=name) for name in ('u', 'v', 'w'))
    u.s[...] = 0.02 * rng.normal(size=u.s.shape)
    v.s[...] = rng.normal(size=v.s.shape)
    residual(u)                                                         # F at u
    A = disc.get_material_data_size_field_mugrid(name='A')
    material.get_algorithmic_tangent(F, A)
    Kv = disc.get_unknown_size_field(name='Kv')
    disc.apply_system_matrix_mugrid(A, v, Kv, formulation='finite_strain')
    eps = 1e-6
    w.s[...] = u.s + eps * v.s
    r_plus = residual(w)
    w.s[...] = u.s - eps * v.s
    derivative = (r_plus - residual(w)) / (2 * eps)
    assert np.max(np.abs(derivative - Kv.s)) < 1e-8 * np.max(np.abs(Kv.s))


def test_finite_strain_newton_on_interface_fitted_grid():
    """Newton-CG with a stiff Neo-Hookean inclusion on the Zecevic grid converges quadratically."""
    disc = make('elasticity', 'bilinear_rectangle', (16, 16), grid='adapted')
    x, phase = grid_adaptation.zecevic(disc, geometry='circle_inclusion', verbose=False)
    disc.grid.set_grid_deformation(x, phase=phase)
    inclusion = disc.grid.phase == 0
    material = neo_hookean(disc, np.where(inclusion, 5.8, 0.58), np.where(inclusion, 3.8, 0.38))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        results = solvers_nonlinear.solve_finite_strain_newton_cg(disc, material, 1.5 * H_FINITE, ninc=2,
                                                                  cg_tol=1e-8, verbose=False)
    for residuals in results['newton_residuals_per_increment']:
        rho = np.asarray(residuals) / residuals[0]                      # relative residuals of the increment
        assert len(rho) <= 7 and rho[-1] < 1e-8                         # converged within 6 Newton steps
        assert rho[-1] < 100 * rho[-2] ** 2                             # quadratic: the tangent is consistent


# ---------------------------------------------------------------------------
# coordinates, shared grid, errors
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('element, nb_pixels', [('bilinear_rectangle', (8, 6)), ('biquadratic_rectangle', (6, 4))])
def test_coordinates_are_physical(element, nb_pixels):
    phi = smooth_map(SIZES[:2], seed=9)
    adapted = make_mapped('elasticity', element, nb_pixels, phi)
    regular = make('elasticity', element, nb_pixels)
    X = regular.get_nodal_points_coordinates().s.copy()
    x = adapted.get_nodal_points_coordinates().s
    np.testing.assert_allclose(x, X + adapted.grid.displacement.s, rtol=0, atol=1e-15)
    np.testing.assert_allclose(x[:, 0], phi(X[:, 0]), rtol=0, atol=1e-14)    # the vertices are mapped exactly
    if adapted.nb_nodes_per_pixel > 1:   # biquadratic: further nodes on the bilinear map of the pixel (subparametric)
        x00, x10, x01, x11 = (np.roll(x[:, 0], (-a, -b), axis=(1, 2)) for a, b in ((0, 0), (1, 0), (0, 1), (1, 1)))
        # periodic images: the right / upper corners of the last pixel column / row are shifted by the cell size
        last = np.indices(nb_pixels) == np.reshape(nb_pixels, (2, 1, 1)) - 1                    # [2, x, y]
        shift_x = np.where(last[0], 1.0, 0.0) * np.array([SIZES[0], 0])[:, None, None]
        shift_y = np.where(last[1], 1.0, 0.0) * np.array([0, SIZES[1]])[:, None, None]
        x10, x01, x11 = x10 + shift_x, x01 + shift_y, x11 + shift_x + shift_y
        np.testing.assert_allclose(x[:, 1], (x00 + x10) / 2, atol=1e-14)
        np.testing.assert_allclose(x[:, 2], (x00 + x01) / 2, atol=1e-14)
        np.testing.assert_allclose(x[:, 3], (x00 + x10 + x01 + x11) / 4, atol=1e-14)
    # the quadrature points move with the grid
    Xq = regular.get_quad_points_coordinates().s.copy()
    xq = adapted.get_quad_points_coordinates().s
    displacement_q = adapted.get_custom_size_quad_field('d_q', (2, 1))
    adapted.apply_N_operator_mugrid(adapted.grid.displacement, displacement_q)
    np.testing.assert_allclose(xq, Xq + displacement_q.s[:, 0], atol=1e-15)


@pytest.mark.parametrize('element, nb_pixels', [('linear_triangles', (8, 6)), ('bilinear_rectangle', (8, 6)),
                                                ('biquadratic_rectangle', (6, 4))])
def test_quadrature_points_lie_on_the_map(element, nb_pixels):
    """x_q is the map of the element at its quadrature point: the bilinear map of the pixel at the Gauss points
    (Q1; Q2, whose further nodes lie on that map), the centroid of the mapped triangle (P1)."""
    phi = smooth_map(SIZES[:2], seed=9)
    disc = make_mapped('elasticity', element, nb_pixels, phi)
    L = np.asarray(SIZES[:2])
    x = phi(disc.grid.regular_vertex_coordinates())                         # the vertices [2, Nx, Ny]
    last = np.indices(nb_pixels) == np.reshape(nb_pixels, (2, 1, 1)) - 1      # [2, x, y]

    def corner(a, b):                     # corner (a, b) of every pixel, periodic images shifted by the cell size
        c = np.roll(x, (-a, -b), axis=(1, 2))
        return c + np.stack([a * last[0] * L[0], b * last[1] * L[1]])

    x00, x10, x01, x11 = corner(0, 0), corner(1, 0), corner(0, 1), corner(1, 1)
    xq = disc.get_quad_points_coordinates().s
    for q in range(xq.shape[1]):
        if element == 'linear_triangles':                     # q = 0: lower triangle, q = 1: upper triangle
            expected = (x00 + x10 + x01) / 3 if q == 0 else (x10 + x01 + x11) / 3
        else:
            xi, eta = disc.quad_points_coord[:, q] / (L / nb_pixels)
            expected = (1 - xi) * (1 - eta) * x00 + xi * (1 - eta) * x10 + (1 - xi) * eta * x01 + xi * eta * x11
        np.testing.assert_allclose(xq[:, q], expected, rtol=0, atol=1e-14)


def test_conductivity_quadrature_weights_are_physical():
    """apply_quadrature_weights of conductivity (an array with the ghost layers): the weights w_q J."""
    disc = make_mapped('conductivity', 'bilinear_rectangle', (8, 6), smooth_map(SIZES[:2]))
    A = disc.get_material_data_size_field_mugrid(name='A')
    A.sg[...] = 0.0                                  # zero ghost layers: the sum of the result is the integral
    A.s[...] = np.eye(2)[:, :, None, None, None]
    weighted = disc.apply_quadrature_weights(A)
    np.testing.assert_allclose(weighted[0, 0].sum(), np.prod(SIZES[:2]), rtol=1e-13)    # sum w_q J = |Y|
    np.testing.assert_array_equal(weighted[0, 1], 0.0)


def test_plot_coordinates_are_the_moved_nodes():
    """The plot helpers draw the nodes of the adapted grid (also the periodic copies), deformed by E . x + u."""
    from muFFTTO import visualization_utils
    phi = smooth_map(SIZES[:2], seed=4)
    nb_pixels = (8, 6)
    disc = make_mapped('elasticity', 'bilinear_rectangle', nb_pixels, phi)
    X = np.stack(np.meshgrid(*[np.linspace(0, L, n + 1) for L, n in zip(SIZES[:2], nb_pixels)], indexing='ij'))
    x = visualization_utils.get_grid_coords_two_dim(disc, physical_coordinates=True)
    np.testing.assert_allclose(x, phi(X), rtol=0, atol=1e-14)
    u = disc.get_unknown_size_field(name='u')
    u.s[...] = 0.0
    E = np.array([[0.1, 0.02], [0.0, -0.05]])
    deformed = visualization_utils.get_deformed_grid_coords_two_dim(disc, E, u, physical_coordinates=True)
    np.testing.assert_allclose(deformed, phi(X) + np.einsum('ij,j...->i...', E, phi(X)), rtol=0, atol=1e-14)


def test_two_discretizations_on_one_grid():
    """The same vertex coordinates for two discretizations, e.g. displacement and damage of phase-field fracture."""
    disc_u = make_mapped('elasticity', 'bilinear_rectangle', (8, 6), smooth_map(SIZES[:2]))
    disc_d = make_mapped('conductivity', 'bilinear_rectangle', (8, 6), smooth_map(SIZES[:2]))
    assert disc_d.grid.discretization is disc_d
    np.testing.assert_array_equal(disc_d.grid.J.s, disc_u.grid.J.s)
    np.testing.assert_array_equal(disc_d.grid.F_inv.s, disc_u.grid.F_inv.s)


def test_regular_grid_context_restores_the_grid():
    disc = make_mapped('conductivity', 'bilinear_rectangle', (8, 6), smooth_map(SIZES[:2]))
    grid = disc.grid
    with pytest.raises(RuntimeError):
        with disc.regular_grid():
            assert not disc.grid.is_adapted
            raise RuntimeError
    assert disc.grid is grid


def test_moved_vertex_phase_and_invalid_grid():
    nb_pixels = (8, 6)
    h = np.asarray(SIZES[:2]) / nb_pixels
    disc = make('elasticity', 'bilinear_rectangle', nb_pixels, grid='adapted')
    X = disc.grid.regular_vertex_coordinates()
    x = X.copy()
    x[0, 3, 2] += 0.3 * h[0]
    phase = np.zeros(nb_pixels)
    phase[2:5, 1:3] = 1
    disc.grid.set_grid_deformation(x, phase=phase)
    np.testing.assert_array_equal(disc.grid.phase, phase)
    # J = 1 +- 0.3 dN/dX h of the moved corner, largest at the Gauss point next to it: (1 + 1/sqrt(3)) / 2
    gauss = (1 + 1 / np.sqrt(3)) / 2
    assert disc.grid.min_J == pytest.approx(1 - 0.3 * gauss) and disc.grid.max_J == pytest.approx(1 + 0.3 * gauss)

    # invalid input: an error, and the grid stays as it was
    before = {name: getattr(disc.grid, name).s.copy() for name in ('displacement', 'F_inv', 'J')}
    x[0, 3, 2] += 1.2 * h[0]               # the node passes its neighbour: J < 0 at a Gauss point
    with pytest.raises(ValueError, match='not a valid grid'):
        disc.grid.set_grid_deformation(x)
    with pytest.raises(ValueError, match='shape'):
        disc.grid.set_grid_deformation(X[:, :4, :4])
    with pytest.raises(ValueError, match='shape'):
        disc.grid.set_grid_deformation(X, phase=phase[:4])
    for name, values in before.items():
        np.testing.assert_array_equal(getattr(disc.grid, name).s, values)
    np.testing.assert_array_equal(disc.grid.phase, phase)

    disc.grid.set_grid_deformation(X)      # without a phase the grid has none
    assert disc.grid.phase is None


# ---------------------------------------------------------------------------
# Hessian operators: H_x u = F^-T [H_X u - grad_x u . H_X x] F^-1
# ---------------------------------------------------------------------------
HESSIAN_ELEMENTS = [('bilinear_rectangle', (8, 6)), ('biquadratic_rectangle', (6, 4)),
                    ('trilinear_hexahedron', (4, 4, 6))]


def hessian_operators(disc):
    if disc.cell.problem_type == 'conductivity':
        return (disc.get_temperature_hessian_size_field, disc.apply_hessian_operator_to_scalar_field_mugrid,
                disc.apply_hessian_operator_transposed_to_scalar_field_mugrid)
    return (disc.get_displacement_hessian_size_field, disc.apply_hessian_operator_to_vector_field_mugrid,
            disc.apply_hessian_operator_transposed_to_vector_field_mugrid)


@pytest.mark.parametrize('element, nb_pixels', HESSIAN_ELEMENTS)
@pytest.mark.parametrize('problem', ['elasticity', 'conductivity'])
def test_hessian_on_new_adapted_grid_is_that_of_the_regular_grid(problem, element, nb_pixels):
    results = []
    for grid in ('regular', 'adapted'):
        disc = make(problem, element, nb_pixels, grid=grid)
        hessian_field, apply_H, apply_Ht = hessian_operators(disc)
        u = disc.get_unknown_size_field(name='u')
        u.s[...] = np.random.default_rng(1).normal(size=u.s.shape)
        H = hessian_field(name='H')
        apply_H(u, H)
        V = hessian_field(name='V')
        V.s[...] = np.random.default_rng(2).normal(size=V.s.shape)
        HtV = disc.get_unknown_size_field(name='HtV')
        apply_Ht(V, HtV)
        results.append((H.s.copy(), HtV.s.copy()))
    for regular, adapted in zip(*results):
        np.testing.assert_allclose(adapted, regular, rtol=0, atol=1e-13 * np.abs(regular).max())


@pytest.mark.parametrize('element, nb_pixels', HESSIAN_ELEMENTS)
def test_hessian_of_an_affine_field_vanishes_on_mapped_grid(element, nb_pixels):
    """u = A x + b is affine in the physical coordinates: H_x u = 0 although H_X u = H_X x != 0 (the correction
    term of the chain rule). The field is not periodic: the pixels at the seam are left out."""
    dim = len(nb_pixels)
    disc = make_mapped('elasticity', element, nb_pixels, smooth_map(SIZES[:dim], strength=0.4))
    x = disc.get_nodal_points_coordinates().s.copy()                   # [dim, n, x, y(, z)], physical
    A = np.random.default_rng(3).normal(size=(dim, dim))
    u = disc.get_unknown_size_field(name='u')
    u.s[...] = np.einsum('ij,jn...->in...', A, x) + 0.3
    H = disc.get_displacement_hessian_size_field(name='H')
    disc.apply_hessian_operator_to_vector_field_mugrid(u, H)
    interior = (Ellipsis,) + (slice(0, -1),) * dim
    reference = disc.get_displacement_hessian_size_field(name='H_reference')     # H_X u, for the scale
    with disc.regular_grid():
        disc.apply_hessian_operator_to_vector_field_mugrid(u, reference)
    assert np.abs(reference.s[interior]).max() > 1e-2                  # the map is curved
    np.testing.assert_allclose(H.s[interior], 0.0, atol=1e-11 * np.abs(reference.s).max())


def test_hessian_on_mapped_grid_equals_finite_differences_of_the_gradient():
    """Q1: H_x u at every Gauss point equals d(grad_x u)/dx of the isoparametric element, from central differences
    of the exact element gradient in the reference coordinates (independent of the library's operators)."""
    nb_pixels = (6, 5)
    phi = smooth_map(SIZES[:2], strength=0.5, seed=5)
    disc = make_mapped('conductivity', 'bilinear_rectangle', nb_pixels, phi)
    u = disc.get_unknown_size_field(name='u')
    u_nodes = np.random.default_rng(4).normal(size=nb_pixels)
    u.s[0, 0] = u_nodes
    H = disc.get_temperature_hessian_size_field(name='H')
    disc.apply_hessian_operator_to_scalar_field_mugrid(u, H)

    L, h = np.asarray(SIZES[:2]), np.asarray(SIZES[:2]) / nb_pixels
    x_vertices = phi(disc.grid.regular_vertex_coordinates())
    corners = [(0, 0), (1, 0), (0, 1), (1, 1)]

    def gradient_x(i, j, xi):            # physical gradient of the bilinear element at local coordinates xi
        dN = np.array([[-(1 - xi[1]), -(1 - xi[0])], [1 - xi[1], -xi[0]], [-xi[1], 1 - xi[0]], [xi[1], xi[0]]])
        x_c = np.array([x_vertices[:, (i + a) % nb_pixels[0], (j + b) % nb_pixels[1]]
                        + np.array([L[0] * (i + a == nb_pixels[0]), L[1] * (j + b == nb_pixels[1])])
                        for a, b in corners])
        u_c = np.array([u_nodes[(i + a) % nb_pixels[0], (j + b) % nb_pixels[1]] for a, b in corners])
        F_xi = x_c.T @ dN                                  # dx / dxi
        return u_c @ dN @ np.linalg.inv(F_xi), F_xi

    delta = 1e-5
    for i in range(nb_pixels[0]):
        for j in range(nb_pixels[1]):
            for q in range(4):
                xi = disc.quad_points_coord[:, q] / h
                _, F_xi = gradient_x(i, j, xi)
                dG_dxi = np.stack([(gradient_x(i, j, xi + delta * e)[0] - gradient_x(i, j, xi - delta * e)[0])
                                   / (2 * delta) for e in np.eye(2)], axis=-1)      # [j, A]
                expected = dG_dxi @ np.linalg.inv(F_xi)                               # d G_j / d x_k
                np.testing.assert_allclose(H.s[0, :, :, q, i, j], expected, rtol=1e-7, atol=1e-7)


@pytest.mark.parametrize('apply_weights', [True, False])
@pytest.mark.parametrize('element, nb_pixels', HESSIAN_ELEMENTS)
@pytest.mark.parametrize('problem', ['elasticity', 'conductivity'])
def test_transposed_hessian_is_the_adjoint_on_mapped_grid(problem, element, nb_pixels, apply_weights):
    """sum w J H_x(u) : V = u . (H_x^T W_x V)   (without weights: sum H_x(u) : V = u . H_x^T V)."""
    dim = len(nb_pixels)
    disc = make_mapped(problem, element, nb_pixels, smooth_map(SIZES[:dim], strength=0.4))
    hessian_field, apply_H, apply_Ht = hessian_operators(disc)
    rng = np.random.default_rng(6)
    u = disc.get_unknown_size_field(name='u')
    u.s[...] = rng.normal(size=u.s.shape)
    V = hessian_field(name='V')
    V.s[...] = rng.normal(size=V.s.shape)
    V.s[...] = 0.5 * (V.s + np.swapaxes(V.s, 1, 2))
    Hu = hessian_field(name='Hu')
    apply_H(u, Hu)
    HtV = disc.get_unknown_size_field(name='HtV')
    apply_Ht(V, HtV, apply_weights=apply_weights)
    weights = disc.quadrature_weights[(slice(None),) + (None,) * dim] * disc.grid.J.s if apply_weights else 1.0
    lhs = np.sum(Hu.s * V.s * weights)
    np.testing.assert_allclose(np.sum(u.s * HtV.s), lhs, rtol=1e-12)


def laplacian_field(disc, name):
    return disc.get_custom_size_quad_field(name, (disc.cell.unknown_shape[0], 1))


@pytest.mark.parametrize('element, nb_pixels', HESSIAN_ELEMENTS)
@pytest.mark.parametrize('problem', ['elasticity', 'conductivity'])
def test_laplacian_on_new_adapted_grid_is_the_element_stencil(problem, element, nb_pixels):
    """F = I: the trace of the physical Hessian is the Laplacian stencil of the element, also transposed."""
    results = []
    for grid in ('regular', 'adapted'):
        disc = make(problem, element, nb_pixels, grid=grid)
        rng = np.random.default_rng(1)
        u, LtV = disc.get_unknown_size_field(name='u'), disc.get_unknown_size_field(name='LtV')
        u.s[...] = rng.normal(size=u.s.shape)
        L, V = laplacian_field(disc, 'L'), laplacian_field(disc, 'V')
        V.s[...] = rng.normal(size=V.s.shape)
        disc.apply_laplacian_operator_mugrid(u, L)
        disc.apply_laplacian_operator_transposed_mugrid(V, LtV)
        results.append((L.s.copy(), LtV.s.copy()))
    for regular, adapted in zip(*results):
        np.testing.assert_allclose(adapted, regular, rtol=0, atol=1e-12 * (np.abs(regular).max() + 1.0))


@pytest.mark.parametrize('apply_weights', [True, False])
@pytest.mark.parametrize('element, nb_pixels', HESSIAN_ELEMENTS)
def test_transposed_laplacian_is_the_adjoint_on_mapped_grid(element, nb_pixels, apply_weights):
    dim = len(nb_pixels)
    disc = make_mapped('elasticity', element, nb_pixels, smooth_map(SIZES[:dim], strength=0.4))
    rng = np.random.default_rng(7)
    u, LtV = disc.get_unknown_size_field(name='u'), disc.get_unknown_size_field(name='LtV')
    u.s[...] = rng.normal(size=u.s.shape)
    L, V = laplacian_field(disc, 'L'), laplacian_field(disc, 'V')
    V.s[...] = rng.normal(size=V.s.shape)
    disc.apply_laplacian_operator_mugrid(u, L)
    disc.apply_laplacian_operator_transposed_mugrid(V, LtV, apply_weights=apply_weights)
    weights = disc.quadrature_weights[(slice(None),) + (None,) * dim] * disc.grid.J.s if apply_weights else 1.0
    np.testing.assert_allclose(np.sum(u.s * LtV.s), np.sum(L.s * V.s * weights), rtol=1e-12)


def test_laplacian_of_a_quadratic_field_on_mapped_grid():
    """Biquadratic elements on a curved grid: u = |x|^2 of the physical coordinates lies in the element space of
    every pixel (the map is bilinear in a pixel), so Delta_x u = 4 exactly (the pixels at the seam left out)."""
    disc = make_mapped('conductivity', 'biquadratic_rectangle', (6, 4), smooth_map(SIZES[:2], strength=0.4))
    x = disc.get_nodal_points_coordinates().s                          # [dim, n, x, y], physical
    u = disc.get_unknown_size_field(name='u')
    u.s[0] = np.sum(x ** 2, axis=0)
    L = laplacian_field(disc, 'L')
    disc.apply_laplacian_operator_mugrid(u, L)
    np.testing.assert_allclose(L.s[..., :-1, :-1], 4.0, rtol=1e-10)


# ---------------------------------------------------------------------------
# hourglass control of the one-point hexahedron
# ---------------------------------------------------------------------------
def hourglass_mode(nb_pixels, alpha):
    """The nodal values that are +-h_alpha (hourglass base vector alpha) in every voxel"""
    I, J, K = np.indices(nb_pixels)
    return (-1.0) ** [J + K, K + I, I + J, I + J + K][alpha]


@pytest.mark.parametrize('problem', ['elasticity', 'conductivity'])
def test_hourglass_stiffness_is_exact_for_parallelepiped_voxels(problem):
    """Voxels that are parallelepipeds (H x = 0): with eps = 1 every pure hourglass mode (component i, mode alpha)
    has the energy of the fully integrated element on the same grid -- the pulled-back mode stiffness."""
    nb_pixels = (4, 6, 4)
    phi = voxelwise_affine_map(nb_pixels)
    discs = {'full': make_mapped(problem, 'trilinear_hexahedron', nb_pixels, phi),
             'one_point': make_mapped(problem, 'trilinear_hexahedron_1Q_hg', nb_pixels, phi, hourglass_eps=1.0)}
    assert discs['one_point'].grid.min_J < 0.95 and discs['one_point'].grid.max_J > 1.05
    assert np.max(np.abs(discs['one_point'].grid.map_hourglass_strain())) < 1e-15
    tensor = isotropic(3) if problem == 'elasticity' else np.array([[1.5, 0.3, 0.1], [0.3, 0.8, 0.2],
                                                                     [0.1, 0.2, 1.1]])
    s_voxel = np.random.default_rng(7).uniform(0.5, 2.0, size=nb_pixels)
    formulation = 'small_strain' if problem == 'elasticity' else None
    for i in range(discs['full'].cell.unknown_shape[0]):
        for alpha in range(4):
            energy = {}
            for name, disc in discs.items():
                s = disc.get_quad_field_scalar(name='s')
                s.s[0, 0] = s_voxel[None]                                # one value per voxel, at every point
                u, Ku = disc.get_unknown_size_field(name='u'), disc.get_unknown_size_field(name='Ku')
                u.s[...] = 0.0
                u.s[i, 0] = hourglass_mode(nb_pixels, alpha)
                disc.apply_system_matrix_mugrid(ScaledMaterial([(s, tensor)]), u, Ku, formulation=formulation)
                energy[name] = np.sum(u.s * Ku.s)
            assert energy['one_point'] == pytest.approx(energy['full'], rel=1e-12), (i, alpha)


def test_hourglass_strain_of_a_physical_linear_field_vanishes():
    """Flanagan-Belytschko's correction on a curved grid: the hourglass strain of u = G x vanishes in every voxel
    (that does not wrap around the periodic boundary), so the control never acts on a constant physical strain;
    without the correction H u = G H x does not."""
    nb_pixels = (6, 4, 8)
    phi = smooth_map(SIZES)
    disc = make_mapped('elasticity', 'trilinear_hexahedron_1Q_hg', nb_pixels, phi)
    G = np.array([[0.3, -0.2, 0.5], [0.1, 0.4, -0.3], [0.2, 0.0, 0.7]])
    u = disc.get_unknown_size_field(name='u')
    u.s[:, 0] = np.einsum('ij,j...->i...', G, phi(disc.grid.regular_vertex_coordinates()))
    disc.fft.communicate_ghosts(u)
    hourglass = disc.hourglass_control
    inner = (Ellipsis, 0, slice(0, -1), slice(0, -1), slice(0, -1))
    hourglass._apply(u)
    assert np.max(np.abs(hourglass.strain.s[inner])) < 1e-15
    hourglass.operator.apply(nodal_field=u, quadrature_point_field=hourglass.strain)    # H u alone
    assert np.max(np.abs(hourglass.strain.s[inner])) > 1e-3


def test_hourglass_control_on_new_adapted_grid_is_that_of_the_regular_grid():
    """F = I: K u and the design derivative of the adapted grid are those of the regular grid."""
    results = {}
    for grid in ('regular', 'adapted'):
        disc = make('elasticity', 'trilinear_hexahedron_1Q_hg', (6, 4, 8), grid=grid)
        rng = np.random.default_rng(1)
        s = disc.get_quad_field_scalar(name='s')
        s.s[...] = rng.uniform(0.1, 1.0, size=s.s.shape)
        u, lam, Ku = (disc.get_unknown_size_field(name=name) for name in ('u', 'lambda', 'Ku'))
        u.s[...] = rng.normal(size=u.s.shape)
        lam.s[...] = rng.normal(size=lam.s.shape)
        material = ScaledMaterial([(s, isotropic(3))])
        disc.apply_system_matrix_mugrid(material, u, Ku, formulation='small_strain')
        results[grid] = (Ku.s.copy(), disc.hourglass_control.design_derivative(material, u, lam))
    for regular, adapted in zip(results['regular'], results['adapted']):
        np.testing.assert_allclose(adapted, regular, rtol=0, atol=1e-13 * np.abs(regular).max())


# ---------------------------------------------------------------------------
# topology optimization: objective terms and their sensitivities
# ---------------------------------------------------------------------------
TO_GRIDS = [('bilinear_rectangle', (6, 4)), ('linear_triangles', (6, 4)), ('trilinear_hexahedron_1Q_hg', (4, 4, 4))]


def central_differences(f, x, nodes, step=1e-6):
    """d f / d x at the nodal entries ``nodes`` (indices into x) by central differences"""
    derivative = []
    for node in nodes:
        x_plus, x_minus = x.copy(), x.copy()
        x_plus[node] += step
        x_minus[node] -= step
        derivative.append((f(x_plus) - f(x_minus)) / (2 * step))
    return np.array(derivative)


def random_nodes(shape, count=5, seed=0):
    rng = np.random.default_rng(seed)
    return [tuple(int(rng.integers(n)) for n in shape) for _ in range(count)]


def test_double_well_on_new_adapted_grid_is_that_of_the_regular_grid():
    from muFFTTO import topology_optimization
    values = {}
    for grid in ('regular', 'adapted'):
        disc = make('conductivity', 'bilinear_rectangle', (6, 4), grid=grid)
        rho = disc.get_scalar_field(name='rho')
        rho.s[...] = np.random.default_rng(3).uniform(size=rho.s.shape)
        derivative = disc.get_scalar_field(name='derivative')
        topology_optimization.partial_der_of_double_well_potential_wrt_density_nodal(disc, rho, derivative)
        values[grid] = (topology_optimization.compute_double_well_potential_nodal(disc, rho), derivative.s.copy())
    assert values['adapted'][0] == values['regular'][0]
    np.testing.assert_array_equal(values['adapted'][1], values['regular'][1])


@pytest.mark.parametrize('element, nb_pixels', ELEMENTS[:2] + [('trilinear_hexahedron_1Q_hg', (4, 4, 6))])
def test_double_well_weights_every_node_with_its_volume(element, nb_pixels):
    """The nodal volumes (|Omega| / N) J_n are the physical ones: a constant phase field gives c^2 (1 - c)^2 |Omega|,
    and a phase field that is one at a single node gives the lumped physical volume of that node."""
    from muFFTTO import topology_optimization
    dim = len(nb_pixels)
    disc = make_mapped('conductivity', element, nb_pixels, smooth_map(SIZES[:dim]))
    rho = disc.get_scalar_field(name='rho')
    rho.s[...] = 0.3
    value = topology_optimization.compute_double_well_potential_nodal(disc, rho)
    assert value == pytest.approx(0.3 ** 2 * 0.7 ** 2 * np.prod(SIZES[:dim]), rel=1e-13)
    ones = disc.get_quad_field_scalar(name='ones')
    ones.s[...] = 1.0
    volume = disc.get_scalar_field(name='volume')
    disc.apply_N_transposed_operator_mugrid(ones, volume)                    # N^T W J 1
    node = (0, 0) + (1,) * dim
    rho.s[...] = 0.0
    rho.s[node] = 2.0                                                        # rho^2 (1 - rho)^2 = 4
    assert topology_optimization.compute_double_well_potential_nodal(disc, rho) == pytest.approx(
        4 * float(volume.s[node]), rel=1e-13)


@pytest.mark.parametrize('element, nb_pixels', TO_GRIDS)
def test_phase_field_sensitivity_on_mapped_grid(element, nb_pixels):
    """d/d rho of eta int |grad rho|^2 + int rho^2 (1 - rho)^2 / eta (nodal quadrature) by central differences."""
    from muFFTTO import topology_optimization
    dim = len(nb_pixels)
    disc = make_mapped('elasticity', element, nb_pixels, smooth_map(SIZES[:dim]))
    rho = disc.get_scalar_field(name='rho')
    rho_0 = np.random.default_rng(4).uniform(size=rho.s.shape)
    eta = 0.3

    def objective(values):
        rho.s[...] = values
        return topology_optimization.objective_function_phase_field(disc, rho, eta=eta, double_well_depth=2.0)

    rho.s[...] = rho_0
    derivative = disc.get_scalar_field(name='derivative')
    topology_optimization.sensitivity_phase_field_term_FE_NEW(disc, rho, p=1, eta=eta, output_array=derivative,
                                                              double_well_depth=2.0)
    nodes = random_nodes(rho_0.shape)
    np.testing.assert_allclose([derivative.s[node] for node in nodes],
                               central_differences(objective, rho_0, nodes), rtol=1e-6)


def simp_material(disc, rho, C_1, p):
    """C(rho) = rho^p C_1 at the quadrature points (rho interpolated with N), a ScaledMaterial"""
    rho_q = disc.get_quad_field_scalar(name='rho_q')
    disc.apply_N_operator_mugrid(rho, rho_q)
    s = disc.get_quad_field_scalar(name='s_simp')
    s.s[...] = rho_q.s ** p
    return ScaledMaterial([(s, C_1)])


@pytest.mark.parametrize('element, nb_pixels', TO_GRIDS)
def test_stress_and_adjoint_sensitivities_on_mapped_grid(element, nb_pixels):
    """With u, lambda fixed: d/d rho of f_sigma = |S_t - S_h|^2 / |S_t|^2 and of lambda^T g(u, rho), g = K(rho) u -
    f(rho) the equilibrium residual (with the hourglass force of one-point hexahedra), by central differences."""
    from muFFTTO import topology_optimization
    dim = len(nb_pixels)
    disc = make_mapped('elasticity', element, nb_pixels, smooth_map(SIZES[:dim]))
    rng = np.random.default_rng(5)
    C_1, p = isotropic(dim), 2
    E = disc.get_gradient_size_field(name='E')
    E_ij = np.array([[1.0, 0.3, 0.1], [0.3, -0.5, 0.2], [0.1, 0.2, 0.4]])[:dim, :dim]
    disc.get_macro_gradient_field_mugrid(E_ij, E)
    u, lam, Ku, f = (disc.get_unknown_size_field(name=name) for name in ('u', 'lambda', 'Ku', 'f'))
    u.s[...] = 0.1 * rng.normal(size=u.s.shape)
    lam.s[...] = rng.normal(size=lam.s.shape)
    rho = disc.get_scalar_field(name='rho')
    rho_0 = rng.uniform(0.2, 1.0, size=rho.s.shape)
    target = np.einsum('ijkl,kl->ij', 0.5 * C_1, E_ij)

    def stress_mismatch(values):
        rho.s[...] = values
        stress = disc.get_homogenized_stress_mugrid(simp_material(disc, rho, C_1, p), u, E, formulation='small_strain')
        return topology_optimization.objective_function_stress_equivalence(disc, stress, target)

    def adjoint_residual(values):
        rho.s[...] = values
        material = simp_material(disc, rho, C_1, p)
        disc.apply_system_matrix_mugrid(material, u, Ku, formulation='small_strain')
        disc.get_rhs_mugrid(material, E, f)                     # f = -B^T W C E
        return float(np.sum(lam.s * (Ku.s - f.s)))

    rho.s[...] = rho_0
    stress = disc.get_homogenized_stress_mugrid(simp_material(disc, rho, C_1, p), u, E, formulation='small_strain')
    d_stress = topology_optimization.partial_derivative_of_objective_function_stress_equivalence_wrt_phase_field_FE(
        disc, C_1, np.zeros_like(C_1), u, E, rho, target, stress, p).s.copy()
    d_adjoint = disc.get_scalar_field(name='d_adjoint')
    topology_optimization.partial_derivative_of_adjoint_potential_wrt_phase_field_FE(
        disc, C_1, np.zeros_like(C_1), u, E, rho, lam, d_adjoint, p=p)
    nodes = random_nodes(rho_0.shape)
    np.testing.assert_allclose([d_stress[node] for node in nodes],
                               central_differences(stress_mismatch, rho_0, nodes), rtol=1e-6)
    np.testing.assert_allclose([d_adjoint.s[node] for node in nodes],
                               central_differences(adjoint_residual, rho_0, nodes), rtol=1e-6)


@pytest.mark.parametrize('element, nb_pixels', [('bilinear_rectangle', (6, 4)), ('linear_triangles', (6, 4)),
                                               ('trilinear_hexahedron', (3, 3, 4))])
def test_flux_and_adjoint_sensitivities_on_mapped_grid(element, nb_pixels):
    """Conductivity, with u, lambda fixed: d/d rho of f_q = |q_t - q_h|^2 / |q_t|^2 and of lambda^T g(u, rho),
    g = K(rho) u - f(rho), by central differences."""
    from muFFTTO import topology_optimization_conductivity as to_conductivity
    dim = len(nb_pixels)
    disc = make_mapped('conductivity', element, nb_pixels, smooth_map(SIZES[:dim]))
    rng = np.random.default_rng(6)
    A_1, p = np.array([[1.0, 0.2, 0.1], [0.2, 0.8, 0.0], [0.1, 0.0, 1.2]])[:dim, :dim], 2
    E = disc.get_gradient_size_field(name='E')
    disc.get_macro_gradient_field_mugrid(np.array([[1.0, -0.4, 0.3][:dim]]), E)
    u, lam, Ku, f = (disc.get_unknown_size_field(name=name) for name in ('u', 'lambda', 'Ku', 'f'))
    u.s[...] = 0.1 * rng.normal(size=u.s.shape)
    lam.s[...] = rng.normal(size=lam.s.shape)
    rho = disc.get_scalar_field(name='rho')
    rho_0 = rng.uniform(0.2, 1.0, size=rho.s.shape)
    target = np.array([[0.5, -0.1, 0.2][:dim]])

    def material(values):
        rho.s[...] = values
        rho_q = disc.get_quad_field_scalar(name='rho_q')
        disc.apply_N_operator_mugrid(rho, rho_q)
        A = disc.get_material_data_size_field_mugrid(name='A_simp')
        A.s[...] = A_1[(...,) + (np.newaxis,) * (dim + 1)] * rho_q.s[0, 0] ** p
        return A

    def flux(values):
        return disc.get_homogenized_stress_mugrid(material_data_field_ijklqxyz=material(values),
                                                  displacement_field_inxyz=u, macro_gradient_field_ijqxyz=E)

    def flux_mismatch(values):
        return to_conductivity.compute_flux_equivalence_potential(actual_flux_ij=flux(values), target_flux_ij=target)

    def adjoint_residual(values):
        A = material(values)
        disc.apply_system_matrix_mugrid(A, u, Ku)
        disc.get_rhs_mugrid(material_data_field_ijklqxyz=A, macro_gradient_field_ijqxyz=E, rhs_inxyz=f)
        return float(np.sum(lam.s * (Ku.s - f.s)))

    actual = flux(rho_0)
    d_flux = to_conductivity.partial_derivative_of_objective_function_flux_equivalence_wrt_phase_field(
        disc, A_1, np.zeros_like(A_1), u, E, rho, target, actual, p).s.copy()
    d_adjoint = disc.get_scalar_field(name='d_adjoint')
    rho.s[...] = rho_0
    to_conductivity.partial_derivative_of_adjoint_potential_wrt_phase_field(
        disc, A_1, np.zeros_like(A_1), u, E, rho, lam, d_adjoint, p=p)
    nodes = random_nodes(rho_0.shape)
    np.testing.assert_allclose([d_flux[node] for node in nodes],
                               central_differences(flux_mismatch, rho_0, nodes), rtol=1e-6)
    np.testing.assert_allclose([d_adjoint.s[node] for node in nodes],
                               central_differences(adjoint_residual, rho_0, nodes), rtol=1e-6)


def test_analytical_double_well_raises_on_adapted_grid():
    from muFFTTO import topology_optimization
    disc = make('conductivity', 'linear_triangles', (6, 4), grid='adapted')
    rho, out = disc.get_scalar_field(name='rho'), disc.get_scalar_field(name='out')
    with pytest.raises(NotImplementedError):
        topology_optimization.compute_double_well_potential_analytical(disc, rho)
    with pytest.raises(NotImplementedError):
        topology_optimization.partial_der_of_double_well_potential_wrt_density_analytical(disc, rho, out)


# ---------------------------------------------------------------------------
# preconditioners: Green, Jacobi, Green-Jacobi, Dual, multigrid
# ---------------------------------------------------------------------------
C_0 = {'elasticity': material_models.get_elastic_material_tensor(dim=2, K=1.0, mu=0.5, kind='linear'),
       'conductivity': np.eye(2)}


def fitted_grid(problem, nb_pixels=(32, 32), contrast=100.0, device='cpu'):
    """The zecevic grid of a circular inclusion (bilinear rectangles) and the material s C_0 (ScaledMaterial), s =
    contrast in the inclusion and 1 in the matrix."""
    disc = make(problem, 'bilinear_rectangle', nb_pixels, grid='adapted', device=device)
    x, phase = grid_adaptation.zecevic(disc, geometry='circle_inclusion', verbose=False)
    disc.grid.set_grid_deformation(x, phase=phase)
    s = disc.get_quad_field_scalar(name='s')
    xp = cupy if device == 'gpu' else np
    s.s[0, 0] = xp.where(disc.grid.phase == 1, contrast, 1.0)[None]
    return disc, ScaledMaterial([(s, C_0[problem])])


def solve_cell_problem(disc, material, M, tol=1e-10):
    """CG for one macroscopic gradient; returns the iterations and <sigma>."""
    formulation = 'small_strain' if disc.cell.problem_type == 'elasticity' else None
    E = disc.get_gradient_size_field(name='E')
    E_macro = np.array([[1.0, 0.3, 0.1], [0.3, -0.5, 0.2], [0.1, 0.2, 0.4]])
    disc.get_macro_gradient_field_mugrid(E_macro[:E.s.shape[0], :E.s.shape[1]], E)
    rhs = disc.get_unknown_size_field(name='rhs')
    disc.get_rhs_mugrid(material, E, rhs)
    u = disc.get_unknown_size_field(name='u')
    u.s[...] = 0.0

    def hessp(v, Kv):
        disc.apply_system_matrix_mugrid(material, v, Kv, formulation=formulation)

    _, info = solvers.conjugate_gradients(disc.communicator, disc.field_collection, hessp, rhs, u, M, tol=tol,
                                          maxiter=5000)
    assert info['converged']
    return info['iterations'], disc.get_homogenized_stress_mugrid(material, u, E, formulation=formulation)


def unit_preconditioner(r, z):
    z.s[...] = r.s


@pytest.mark.parametrize('problem', ['elasticity', 'conductivity'])
def test_all_preconditioners_solve_on_fitted_grid(problem):
    """All five preconditioners (the multigrid: elasticity) give the same solution on an interface-fitted grid
    (J from 0.03 to 2.4, contrast 100), each with far fewer CG iterations than none."""
    from muFFTTO import multigrid
    disc, material = fitted_grid(problem)
    formulation = 'small_strain' if problem == 'elasticity' else None
    unit = preconditioners.isotropic_identity(2) if problem == 'elasticity' else np.eye(2)
    candidates = {'Green': preconditioners.Green(disc, 100.0 * C_0[problem], formulation=formulation),
                  'Jacobi': preconditioners.Jacobi(disc, material, formulation=formulation),
                  'Green-Jacobi': preconditioners.GreenJacobi(disc, unit, material, formulation=formulation),
                  'Dual': preconditioners.Dual(disc, C_0[problem], material, formulation=formulation)}
    if problem == 'elasticity':
        mg = multigrid.Multigrid(disc, C_0[problem])
        mg.scale.s[...] = material.terms[0][0].s
        mg.setup()
        candidates['multigrid'] = mg
    iterations, reference = solve_cell_problem(disc, material, unit_preconditioner)
    for name, M in candidates.items():
        iterations_M, stress = solve_cell_problem(disc, material, M.apply)
        np.testing.assert_allclose(stress, reference, rtol=1e-7, atol=1e-7 * np.abs(reference).max(), err_msg=name)
        assert iterations_M < 0.6 * iterations, (name, iterations_M, iterations)
    if problem == 'elasticity':
        assert solve_cell_problem(disc, material, mg.apply)[0] < 60


def test_all_preconditioners_with_hourglass_control_on_mapped_grid():
    """One-point hexahedra with hourglass control on a curved 3D grid (contrast 100): the five preconditioners give
    the same solution, each with fewer CG iterations than none (random voxels: Jacobi helps little, also on the
    regular grid)."""
    from muFFTTO import multigrid
    disc = make_mapped('elasticity', 'trilinear_hexahedron_1Q_hg', (16, 16, 16), smooth_map(SIZES))
    s = disc.get_quad_field_scalar(name='s')
    s.s[...] = np.where(np.random.default_rng(9).uniform(size=s.s.shape) < 0.3, 100.0, 1.0)
    C_iso = isotropic(3)
    material = ScaledMaterial([(s, C_iso)])
    mg = multigrid.Multigrid(disc, C_iso)
    mg.scale.s[...] = s.s
    mg.setup()
    candidates = {'Green': preconditioners.Green(disc, 100.0 * C_iso, formulation='small_strain'),
                  'Jacobi': preconditioners.Jacobi(disc, material, formulation='small_strain'),
                  'Green-Jacobi': preconditioners.GreenJacobi(disc, preconditioners.isotropic_identity(3), material,
                                                              formulation='small_strain'),
                  'Dual': preconditioners.Dual(disc, C_iso, material, formulation='small_strain'),
                  'multigrid': mg}
    iterations, reference = solve_cell_problem(disc, material, unit_preconditioner)
    for name, M in candidates.items():
        iterations_M, stress = solve_cell_problem(disc, material, M.apply)
        np.testing.assert_allclose(stress, reference, rtol=1e-7, atol=1e-7 * np.abs(reference).max(), err_msg=name)
        assert iterations_M < (0.9 if name == 'Jacobi' else 0.6) * iterations, (name, iterations_M, iterations)


def dual_applied(disc, material, problem, seed=3):
    formulation = 'small_strain' if problem == 'elasticity' else None
    r = disc.get_unknown_size_field(name='r')
    r.s[...] = np.random.default_rng(seed).normal(size=r.s.shape)
    z = disc.get_unknown_size_field(name='z')
    preconditioners.Dual(disc, C_0[problem], material, formulation=formulation).apply(r, z)
    return z.s.copy()


@pytest.mark.parametrize('problem', ['elasticity', 'conductivity'])
@pytest.mark.parametrize('element', ['linear_triangles', 'bilinear_rectangle'])
def test_dual_on_new_adapted_grid_is_the_regular_dual(problem, element):
    """F = I: the dual of the pulled-back tangent is the dual material of the regular grid (full field and
    ScaledMaterial)."""
    results = {}
    for grid in ('regular', 'adapted'):
        disc = make(problem, element, (8, 6), grid=grid)
        s = disc.get_quad_field_scalar(name='s')
        s.s[...] = np.random.default_rng(5).uniform(0.1, 1.0, size=s.s.shape)
        results[grid] = (dual_applied(disc, random_material(disc), problem),
                         dual_applied(disc, ScaledMaterial([(s, C_0[problem])]), problem))
    for regular, adapted in zip(results['regular'], results['adapted']):
        np.testing.assert_allclose(adapted, regular, rtol=0, atol=1e-13 * np.abs(regular).max())


def test_dual_follows_the_scale_on_adapted_grid():
    """Dual of s C_ref on an adapted grid: a new scale is used at the next application, without an update; a full
    field is the same preconditioner."""
    disc = make_mapped('elasticity', 'bilinear_rectangle', (8, 6), smooth_map(SIZES[:2]))
    s = disc.get_quad_field_scalar(name='s')
    s.s[...] = 1.0
    material = ScaledMaterial([(s, C_0['elasticity'])])
    dual = preconditioners.Dual(disc, C_0['elasticity'], material, formulation='small_strain', name='dual-scaled')
    s.s[...] = np.random.default_rng(6).uniform(0.1, 1.0, size=s.s.shape)
    r = disc.get_unknown_size_field(name='r')
    r.s[...] = np.random.default_rng(3).normal(size=r.s.shape)
    z = disc.get_unknown_size_field(name='z')
    dual.apply(r, z)
    C = disc.get_material_data_size_field_mugrid(name='C_full')
    C.s[...] = C_0['elasticity'][..., None, None, None] * s.s[0, 0][None, None, None, None]
    np.testing.assert_allclose(z.s, dual_applied(disc, C, 'elasticity'), rtol=1e-12, atol=1e-13 * np.abs(z.s).max())


@pytest.mark.parametrize('element, nb_pixels', [('linear_triangles', (8, 6)), ('bilinear_rectangle', (8, 6)),
                                                ('trilinear_hexahedron', (4, 4, 6))])
@pytest.mark.parametrize('problem', ['elasticity', 'conductivity'])
def test_pull_back_compliance_inverts_the_pulled_back_tangent(problem, element, nb_pixels):
    """S~ = F^T C^-1 F / J is the inverse of C~ = J F^-1 C F^-T (conductivity) or a generalised inverse,
    C~ S~ C~ = C~, with the symmetric-strain inverse of C (elasticity); the pull-back of s C_0 (ScaledMaterial)
    equals that of its field."""
    dim = len(nb_pixels)
    disc = make_mapped(problem, element, nb_pixels, smooth_map(SIZES[:dim]))
    C = random_material(disc)
    C_tilde = disc.grid.pull_back_tangent(C, name='C_tilde').s
    compliance = disc.get_material_data_size_field_mugrid(name='compliance')
    compliance.s[...] = preconditioners._pointwise_inverse(C.s, problem == 'elasticity', np)
    S_tilde = disc.grid.pull_back_compliance(compliance, name='S_tilde').s
    n = dim ** 2 if problem == 'elasticity' else dim
    spatial = C_tilde.shape[4:] if problem == 'elasticity' else C_tilde.shape[2:]
    as_matrices = (lambda T: np.moveaxis(T.reshape((n, n) + spatial), (0, 1), (-2, -1)))
    A, S = as_matrices(C_tilde), as_matrices(S_tilde)
    if problem == 'conductivity':
        np.testing.assert_allclose(A @ S, np.broadcast_to(np.eye(n), A.shape), atol=1e-12)
    else:
        np.testing.assert_allclose(A @ S @ A, A, atol=1e-12 * np.abs(A).max())

    s = disc.get_quad_field_scalar(name='s')
    s.s[...] = np.random.default_rng(2).uniform(0.5, 2.0, size=s.s.shape)
    tensor = C_0[problem] if dim == 2 else (isotropic(3) if problem == 'elasticity' else np.eye(3))
    field = disc.get_material_data_size_field_mugrid(name='C_field')
    field.s[...] = tensor[(...,) + (None,) * (dim + 1)] * s.s[0, 0]
    scaled = disc.grid.pull_back_tangent(ScaledMaterial([(s, tensor)]), name='scaled').s.copy()
    np.testing.assert_allclose(scaled, disc.grid.pull_back_tangent(field, name='field').s, rtol=1e-14,
                               atol=1e-14 * np.abs(scaled).max())


def multigrid_cycle(disc, scale, seed=0, **kwargs):
    from muFFTTO import multigrid
    mg = multigrid.Multigrid(disc, C_0['elasticity'], **kwargs)
    mg.scale.s[...] = scale
    mg.setup()
    r, z = disc.get_unknown_size_field(name='r'), disc.get_unknown_size_field(name='z')
    r.s[...] = np.random.default_rng(seed).standard_normal(r.s.shape)
    mg.apply(r, z)
    return mg, z.s.copy()


@pytest.mark.parametrize('element', ['linear_triangles', 'bilinear_rectangle'])
def test_multigrid_on_new_adapted_grid_is_the_regular_multigrid(element):
    """F = I: the levels with the pulled-back tangent give the cycle of the scale-based levels (lmax='power')."""
    regular_disc = make('elasticity', element, (16, 16))
    scale = 10.0 ** np.random.default_rng(3).uniform(-3, 0, size=regular_disc.get_quad_field_scalar(name='s').s.shape)
    mg, regular = multigrid_cycle(regular_disc, scale, lmax='power')
    assert not mg.tensor_material
    mg, adapted = multigrid_cycle(make('elasticity', element, (16, 16), grid='adapted'), scale)
    assert mg.tensor_material and len(mg.levels) == 3
    np.testing.assert_allclose(adapted, regular, rtol=0, atol=1e-13 * np.abs(regular).max())


@pytest.mark.parametrize('element', ['linear_triangles', 'bilinear_rectangle'])
def test_multigrid_on_adapted_grid_is_spd_with_the_physical_operator(element):
    """On a mapped grid the fine operator of the multigrid is the system matrix of the physical grid, and the
    cycle is symmetric positive definite on the zero-mean vectors."""
    disc = make_mapped('elasticity', element, (16, 16), smooth_map(SIZES[:2]))
    rng = np.random.default_rng(4)
    scale = 10.0 ** rng.uniform(-2, 0, size=disc.get_quad_field_scalar(name='s').s.shape)
    mg, _ = multigrid_cycle(disc, scale)
    u, Ku, Ku_mg = (disc.get_unknown_size_field(name=name) for name in ('u', 'Ku', 'Ku_mg'))
    u.s[...] = rng.standard_normal(u.s.shape)
    disc.apply_system_matrix_mugrid(mg.material, u, Ku, formulation='small_strain')
    mg.apply_K(u, Ku_mg)
    np.testing.assert_allclose(Ku_mg.s, Ku.s, rtol=0, atol=1e-12 * np.abs(Ku.s).max())

    r, z = disc.get_unknown_size_field(name='r'), disc.get_unknown_size_field(name='z')
    vectors = [rng.standard_normal(r.s.shape) for _ in range(2)]
    vectors = [v - v.mean(axis=(2, 3), keepdims=True) for v in vectors]
    images = []
    for v in vectors:
        r.s[...] = v
        mg.apply(r, z)
        images.append(z.s.copy())
    a, b = vectors
    Ma, Mb = images
    assert np.sum(b * Ma) == pytest.approx(np.sum(a * Mb), rel=1e-9)
    assert np.sum(a * Ma) > 0 and np.sum(b * Mb) > 0


def test_multigrid_options_on_adapted_grids():
    from muFFTTO import multigrid
    disc = make('elasticity', 'bilinear_rectangle', (8, 8), grid='adapted')
    for options in ({'lmax': 'bound'}, {'precision': 'single'}):
        with pytest.raises(NotImplementedError):
            multigrid.Multigrid(disc, C_0['elasticity'], **options)
    with pytest.raises(NotImplementedError):
        multigrid.Multigrid(make('elasticity', 'biquadratic_rectangle', (8, 8), grid='adapted'), C_0['elasticity'])


# ---------------------------------------------------------------------------
# CPU = GPU, serial = MPI
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not HAS_GPU, reason='no GPU')
@pytest.mark.parametrize('element, nb_pixels', [('bilinear_rectangle', (8, 6)), ('trilinear_hexahedron', (4, 4, 6)),
                                                ('trilinear_hexahedron_1Q_hg', (4, 4, 6))])
def test_cpu_and_gpu_agree(element, nb_pixels):
    dim = len(nb_pixels)
    results = {}
    for device in ('cpu', 'gpu'):
        disc = make_mapped('elasticity', element, nb_pixels, smooth_map(SIZES[:dim]), device=device)
        C = random_material(disc)
        u = disc.get_unknown_size_field(name='u')
        u.s[...] = (cupy if device == 'gpu' else np).asarray(np.random.default_rng(10).normal(size=u.s.shape))
        Ku = disc.get_unknown_size_field(name='Ku')
        disc.apply_system_matrix_mugrid(C, u, Ku, formulation='small_strain')
        E = disc.get_gradient_size_field(name='E')
        disc.get_macro_gradient_field_mugrid(np.eye(dim), E)
        stress = disc.get_homogenized_stress_mugrid(C, u, E, formulation='small_strain')
        results[device] = (to_host(Ku.s), to_host(disc.grid.J.s), stress)
    for cpu, gpu in zip(results['cpu'], results['gpu']):
        np.testing.assert_allclose(gpu, cpu, rtol=1e-12, atol=1e-12 * np.max(np.abs(cpu)))


@pytest.mark.skipif(not HAS_GPU, reason='no GPU')
@pytest.mark.parametrize('element, nb_pixels', [('bilinear_rectangle', (8, 6)), ('trilinear_hexahedron', (4, 4, 6))])
def test_hessian_laplacian_and_nodal_volume_cpu_and_gpu_agree(element, nb_pixels):
    dim = len(nb_pixels)
    results = {}
    for device in ('cpu', 'gpu'):
        xp = cupy if device == 'gpu' else np
        disc = make_mapped('elasticity', element, nb_pixels, smooth_map(SIZES[:dim]), device=device)
        rng = np.random.default_rng(12)
        u, out = disc.get_unknown_size_field(name='u'), disc.get_unknown_size_field(name='out')
        u.s[...] = xp.asarray(rng.normal(size=u.s.shape))
        H = disc.get_displacement_hessian_size_field(name='H')
        disc.apply_hessian_operator_to_vector_field_mugrid(u, H)
        H_u = to_host(H.s).copy()
        H.s[...] = xp.asarray(rng.normal(size=H.s.shape))
        disc.apply_hessian_operator_transposed_to_vector_field_mugrid(H, out)
        H_T = to_host(out.s).copy()
        L = laplacian_field(disc, 'L')
        disc.apply_laplacian_operator_mugrid(u, L)
        L_u = to_host(L.s).copy()
        L.s[...] = xp.asarray(rng.normal(size=L.s.shape))
        disc.apply_laplacian_operator_transposed_mugrid(L, out)
        results[device] = (H_u, H_T, L_u, to_host(out.s).copy(), to_host(disc.grid.nodal_volume_change()))
    for cpu, gpu in zip(results['cpu'], results['gpu']):
        np.testing.assert_allclose(gpu, cpu, rtol=0, atol=1e-12 * np.max(np.abs(cpu)))


@pytest.mark.skipif(not HAS_GPU, reason='no GPU')
def test_dual_and_multigrid_cpu_and_gpu_agree():
    from muFFTTO import multigrid
    results = {}
    for device in ('cpu', 'gpu'):
        disc, material = fitted_grid('elasticity', nb_pixels=(16, 16), device=device)
        xp = cupy if device == 'gpu' else np
        r, z = disc.get_unknown_size_field(name='r'), disc.get_unknown_size_field(name='z')
        r.s[...] = xp.asarray(np.random.default_rng(3).normal(size=r.s.shape))
        preconditioners.Dual(disc, C_0['elasticity'], material, formulation='small_strain').apply(r, z)
        dual = to_host(z.s).copy()
        mg = multigrid.Multigrid(disc, C_0['elasticity'])
        mg.scale.s[...] = material.terms[0][0].s
        mg.setup()
        mg.apply(r, z)
        results[device] = (dual, to_host(z.s).copy())
    for cpu, gpu in zip(results['cpu'], results['gpu']):
        np.testing.assert_allclose(gpu, cpu, rtol=0, atol=1e-11 * np.max(np.abs(cpu)))


def compute_reference_values():
    """Effective tangents on a mapped and on an adapted grid, the solution with the multigrid (agglomerated on rank
    0 on 2 ranks) and with the dual preconditioner (the same numbers on any number of ranks)."""
    disc = make_mapped('elasticity', 'bilinear_rectangle', (8, 8), smooth_map(SIZES[:2]))
    C = disc.get_material_data_size_field_mugrid(name='C')    # a function of the global position: rank independent
    lam = 1.0 + 0.5 * np.sin(2 * np.pi * np.asarray(disc.fft.coords)[0])                 # [x, y]
    eye = np.eye(2)
    C.s[...] = (np.einsum('ij,kl->ijkl', eye, eye)[..., None, None, None] * lam[None, None, None, None, None]
                + (np.einsum('ik,jl->ijkl', eye, eye) + np.einsum('il,jk->ijkl', eye, eye))[..., None, None, None])
    C_mapped = effective_tangent(disc, C, isotropic(2), 'small_strain')

    disc = make('conductivity', 'bilinear_rectangle', (16, 16), grid='adapted')
    x, phase = grid_adaptation.zecevic(disc, geometry='circle_inclusion', verbose=False)
    disc.grid.set_grid_deformation(x, phase=phase)
    C = disc.get_material_data_size_field_mugrid(name='C')
    C.s[...] = np.eye(2)[:, :, None, None, None] * np.where(disc.grid.phase == 1, 10.0, 1.0)[None, None, None]
    A_adapted = effective_tangent(disc, C, np.eye(2), None)

    # the first moment of the cell, int x dx = sum w_q J x_q, from the quadrature points of every rank
    moment = disc.get_custom_size_quad_field('moment', (2, 1))
    moment.s[:, 0] = disc.get_quad_points_coordinates().s
    first_moment = disc.integrate_over_cell_mugrid(moment)

    from muFFTTO import multigrid
    disc, material = fitted_grid('elasticity')
    mg = multigrid.Multigrid(disc, C_0['elasticity'])
    mg.scale.s[...] = material.terms[0][0].s
    mg.setup()
    sigma_multigrid = solve_cell_problem(disc, material, mg.apply)[1]
    dual = preconditioners.Dual(disc, C_0['elasticity'], material, formulation='small_strain')
    sigma_dual = solve_cell_problem(disc, material, dual.apply)[1]

    # one-point hexahedra with hourglass control on a curved grid (its correction exchanges ghost values)
    disc = make_mapped('elasticity', 'trilinear_hexahedron_1Q_hg', (8, 8, 8), smooth_map(SIZES))
    s = disc.get_quad_field_scalar(name='s')
    position = np.asarray(disc.fft.coords)                                # [3, x, y, z], the global position
    s.s[0, 0, 0] = 1.0 + 0.9 * np.sin(2 * np.pi * position[0]) * np.cos(2 * np.pi * position[2])
    material = ScaledMaterial([(s, isotropic(3))])
    green = preconditioners.Green(disc, isotropic(3), formulation='small_strain')
    sigma_hourglass = solve_cell_problem(disc, material, green.apply)[1]
    mg_hourglass = multigrid.Multigrid(disc, isotropic(3))
    mg_hourglass.scale.s[...] = s.s
    mg_hourglass.setup()
    sigma_hourglass_multigrid = solve_cell_problem(disc, material, mg_hourglass.apply)[1]

    # TO on the same grid: the nodal double well (volume change of the nodes) and the adjoint sensitivity with its
    # hourglass part (physical weights)
    from muFFTTO import topology_optimization
    rho, lam, d_adjoint = (disc.get_scalar_field(name=name) for name in ('rho', 'lambda_to', 'd_adjoint'))
    rho.s[0, 0] = 0.5 + 0.4 * np.sin(2 * np.pi * position[1])
    lam.s[0, 0] = np.cos(2 * np.pi * (position[0] + position[2]))
    lam_vector = disc.get_unknown_size_field(name='lambda_vector')
    lam_vector.s[...] = lam.s
    u = disc.get_unknown_size_field(name='u')                           # the solution of the multigrid run
    E = disc.get_gradient_size_field(name='E')
    double_well = topology_optimization.compute_double_well_potential_nodal(disc, rho)
    topology_optimization.partial_derivative_of_adjoint_potential_wrt_phase_field_FE(
        disc, isotropic(3), np.zeros((3, 3, 3, 3)), u, E, rho, lam_vector, d_adjoint, p=2)
    sensitivity_norm = disc.communicator.sum(np.float64(np.sum(d_adjoint.s ** 2)))

    # the Laplacian (trace of the physical Hessian) and its transpose on a curved grid
    disc = make_mapped('elasticity', 'bilinear_rectangle', (8, 8), smooth_map(SIZES[:2]))
    position = np.asarray(disc.fft.coords)                                # [2, x, y], the global position
    u = disc.get_unknown_size_field(name='u')
    u.s[:, 0] = np.stack([np.sin(2 * np.pi * position[0]) * np.cos(2 * np.pi * position[1]),
                          np.cos(2 * np.pi * (position[0] + position[1]))])
    tau, L = laplacian_field(disc, 'tau'), laplacian_field(disc, 'L')
    tau.s[...] = np.sin(2 * np.pi * position[1])
    L_tau = disc.get_unknown_size_field(name='L_tau')
    disc.apply_laplacian_operator_transposed_mugrid(tau, L_tau)
    laplacian_adjoint = disc.communicator.sum(np.float64(np.sum(u.s * L_tau.s)))      # u . L^T W tau
    disc.apply_laplacian_operator_mugrid(u, L)
    L.s[...] = L.s ** 2
    laplacian_energy = disc.integrate_over_cell_mugrid(L)                             # int |Delta u|^2 dx

    # two-sided bounds on a curved grid (their projection is a CG with global dot products)
    from muFFTTO.error_bounds import TwoSidedBounds2D
    cell = domain.PeriodicUnitCell(domain_size=[1.0, 1.0], problem_type='conductivity')
    disc = domain.Discretization(cell, nb_of_pixels_global=(16, 16), element_type='linear_triangles', grid='adapted')
    disc.grid.set_grid_deformation(smooth_map([1.0, 1.0])(disc.grid.regular_vertex_coordinates()))
    position = np.asarray(disc.fft.coords)
    A = disc.get_material_data_size_field_mugrid(name='A')
    A.s[...] = np.eye(2)[:, :, None, None, None] * (1.0 + 0.5 * np.sin(2 * np.pi * position[0]))
    E = disc.get_gradient_size_field(name='E')
    disc.get_macro_gradient_field_mugrid(macro_gradient_ij=np.array([1.0, 0.0]), macro_gradient_field_ijqxyz=E)
    u = disc.get_unknown_size_field(name='u')
    u.s[0, 0] = 0.05 * np.sin(2 * np.pi * position[0]) * np.cos(2 * np.pi * position[1])
    bounds = TwoSidedBounds2D(disc, A, E, np.array([1.0, 0.0]), projection_tol=1e-10)
    two_sided_bounds = bounds(u)
    return {'C_mapped': C_mapped.tolist(), 'A_adapted': A_adapted.tolist(),
            'sigma_multigrid': np.asarray(sigma_multigrid).tolist(), 'sigma_dual': np.asarray(sigma_dual).tolist(),
            'first_moment': np.asarray(first_moment).tolist(), 'tail': mg.tail is not None,
            'sigma_hourglass': np.asarray(sigma_hourglass).tolist(),
            'sigma_hourglass_multigrid': np.asarray(sigma_hourglass_multigrid).tolist(),
            'double_well': float(double_well), 'sensitivity_norm': float(sensitivity_norm),
            'laplacian_adjoint': float(laplacian_adjoint), 'laplacian_energy': np.asarray(laplacian_energy).tolist(),
            'two_sided_bounds': list(two_sided_bounds)}


@pytest.mark.skipif(MPI.COMM_WORLD.size > 1, reason='driver test: it spawns its own mpirun, run it without mpirun')
def test_serial_and_mpi_give_the_same_results(tmp_path):
    if not any(os.access(os.path.join(path, 'mpirun'), os.X_OK)
               for path in os.environ.get('PATH', '').split(os.pathsep)):
        pytest.skip('mpirun not found')
    import muGrid
    if not muGrid.has_mpi:
        pytest.skip('muGrid built without MPI (e.g. the PyPI wheel)')
    # importing mpi4py initialised MPI in this process; its environment variables make a nested mpirun fail
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith(('OMPI_', 'PMIX_', 'PMI_'))}
    results = {}
    for nb_ranks in (1, 2):
        output = tmp_path / f'grids_{nb_ranks}.json'
        run = subprocess.run(['mpirun', '-n', str(nb_ranks), sys.executable, '-m', 'mpi4py', __file__, str(output)],
                             env=environment, capture_output=True, text=True)
        assert run.returncode == 0, f'mpirun -n {nb_ranks} failed:\n{run.stdout}\n{run.stderr}'
        results[nb_ranks] = json.loads(output.read_text())
    for name in ('C_mapped', 'A_adapted', 'sigma_multigrid', 'sigma_dual', 'first_moment', 'sigma_hourglass',
                 'sigma_hourglass_multigrid', 'double_well', 'sensitivity_norm', 'laplacian_adjoint',
                 'laplacian_energy', 'two_sided_bounds'):
        np.testing.assert_allclose(results[2][name], results[1][name], rtol=1e-9, atol=1e-11, err_msg=name)
    np.testing.assert_allclose(results[1]['sigma_hourglass_multigrid'], results[1]['sigma_hourglass'], rtol=1e-9)
    assert results[2]['tail'] and not results[1]['tail']          # 2 ranks: the coarse levels on rank 0



# ---------------------------------------------------------------------------
# isoparametric biquadratic elements: the positions of all nodes
# ---------------------------------------------------------------------------
def _curved_row_map(points, amplitude=0.03, row=0.5):
    """y' = y + f(x) g(y): the row y = row follows f(x) = a sin(2 pi x), the bottom row and the top stay straight"""
    f = amplitude * np.sin(2 * np.pi * points[0])
    g = np.where(points[1] <= row, points[1] / row, (1 - points[1]) / (1 - row))
    moved = points.copy()
    moved[1] = points[1] + f * g
    return moved


@pytest.mark.parametrize('nodes', ['all', 'vertices'])
def test_biquadratic_elements_follow_a_curved_row(nodes):
    """The area under a curved row of nodes, over half the period: with the positions of all nodes the edges of the
    elements are the quadratic interpolants of the curve (Simpson's rule of f, isoparametric), with the vertices only
    they are chords (the trapezoidal rule, subparametric). Both to round-off."""
    n = 8
    cell = domain.PeriodicUnitCell(domain_size=[1.0, 1.0], problem_type='elasticity')
    disc = domain.Discretization(cell, nb_of_pixels_global=(n, n), element_type='biquadratic_rectangle', grid='adapted')
    if nodes == 'all':
        disc.grid.set_grid_deformation(_curved_row_map(disc.grid.regular_node_coordinates()))
    else:
        disc.grid.set_grid_deformation(_curved_row_map(disc.grid.regular_vertex_coordinates()))
    below = (np.arange(n)[:, None] < n // 2) & (np.arange(n)[None, :] < n // 2)       # x < 1/2, y < the row
    area = np.sum(np.asarray(disc.quadrature_weights)[:, None, None] * to_host(disc.grid.J.s) * below)
    x = np.arange(n // 2 + 1) / n
    f = 0.03 * np.sin(2 * np.pi * x)
    f_mid = 0.03 * np.sin(2 * np.pi * (x[1:] + x[:-1]) / 2)
    rule = np.sum(f[:-1] + 4 * f_mid + f[1:]) / (6 * n) if nodes == 'all' else np.sum(f[:-1] + f[1:]) / (2 * n)
    assert area == pytest.approx(0.25 + rule, rel=1e-13)
    assert abs(area - (0.25 + 0.03 / np.pi)) < (2e-6 if nodes == 'all' else 1e-3)


def test_all_node_coordinates_reproduce_the_vertex_map():
    """The nodes that the vertex map places (multilinear in every pixel), given as all nodes: the same F^-1 and J; and
    a wrong shape is rejected."""
    cell = domain.PeriodicUnitCell(domain_size=[1.0, 0.7], problem_type='elasticity')
    disc = domain.Discretization(cell, nb_of_pixels_global=(6, 4), element_type='biquadratic_rectangle', grid='adapted')
    X = disc.grid.regular_vertex_coordinates()
    disc.grid.set_grid_deformation(X + 0.02 * np.sin(2 * np.pi * X[::-1] / np.reshape([0.7, 1.0], (2, 1, 1))))
    F_inv, J = to_host(disc.grid.F_inv.s).copy(), to_host(disc.grid.J.s).copy()
    nodes = disc.grid.regular_node_coordinates()                                # [2, 12, 8]
    d = to_host(disc.grid.displacement.s)                                       # [2, 4, 6, 4] (serial)
    for n, (ox, oy) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        nodes[:, ox::2, oy::2] += d[:, n]
    disc.grid.set_grid_deformation(nodes)
    np.testing.assert_allclose(to_host(disc.grid.F_inv.s), F_inv, rtol=0, atol=1e-13)
    np.testing.assert_allclose(to_host(disc.grid.J.s), J, rtol=0, atol=1e-13)
    with pytest.raises(ValueError, match='all nodes'):
        disc.grid.set_grid_deformation(nodes[:, :-1])


# ---------------------------------------------------------------------------
# grid adaptation: rectangular grids, bodies with faces
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('method', ['zecevic', 'snap'])
def test_adaptation_on_a_rectangular_grid(method):
    """A grid of 32 x 16 square pixels (cell 1 x 0.5): valid, and the fitted grid misassigns much less area than the
    staircase of the regular grid."""
    d_g, phase, info = grid_adaptation.adapt_grid((32, 16), 'circle_inclusion', method=method, verbose=False)
    assert d_g.shape == (2, 32, 16) and phase.shape == (32, 16)
    assert info['min_gauss_J'] > 0
    regular = grid_adaptation.grid_quality(np.zeros_like(d_g), phase, 'circle_inclusion')
    assert info['misassigned_area'] < 0.5 * regular['misassigned_area']


@pytest.mark.parametrize('boundary', ['sliding', 'fixed'])
def test_adaptation_of_a_body_with_faces(boundary):
    """The geometry on the body (a circle cut by the bottom face), the void frame kept, the nodes of the faces only
    along them ('sliding') or kept ('fixed'); the nodes of the interface on the circle; a sliding face stays planar
    for boundary_constraints."""
    body = domain.Domain([1.0, 1.0], 'elasticity', boundaries={'bottom': 'sliding', 'top': 'free', 'left': 'free'},
                         void_thickness=1 / 16)
    disc = domain.Discretization(body, nb_of_pixels_global=(32, 32), element_type='bilinear_rectangle',
                                 grid='adapted')
    X = disc.grid.regular_vertex_coordinates()

    def circle(points):                                # on the body: radius 0.3 around (0.5, 0.25)
        return ((points[0] - 0.5) ** 2 + (points[1] - 0.25) ** 2 > 0.3 ** 2).astype(float)

    x, phase = grid_adaptation.zecevic(disc, circle, boundary=boundary, verbose=False)
    disc.grid.set_grid_deformation(x, phase=phase)
    (i0, j0), n, h = disc.body_pixel_offset, 32, 1 / 32
    body_nodes = np.zeros(X.shape[1:], dtype=bool)
    body_nodes[i0:i0 + n + 1, j0:j0 + n + 1] = True
    np.testing.assert_array_equal(x[:, ~body_nodes], X[:, ~body_nodes])                 # the frame
    faces = body_nodes.copy()
    faces[i0 + 1:i0 + n, j0 + 1:j0 + n] = False
    bottom = np.zeros_like(faces)
    bottom[i0:i0 + n + 1, j0] = True
    np.testing.assert_array_equal(x[1, bottom], X[1, bottom])                          # planar
    if boundary == 'fixed':
        np.testing.assert_array_equal(x[:, faces], X[:, faces])
    else:
        assert np.abs(x[0, bottom] - X[0, bottom]).max() > 0.1 * h                    # slides along it
    radius = np.hypot(x[0] - disc.body_origin[0] - 0.5, x[1] - disc.body_origin[1] - 0.25)
    assert np.sum(np.abs(radius - 0.3) < 1e-3 * h) > 20                               # on the circle (regular: 0)
    disc.boundary_constraints()                                                        # the sliding face: planar

if __name__ == '__main__':
    # entry point of test_serial_and_mpi_give_the_same_results: mpirun -n <n> python test_grids.py <output.json>
    warnings.simplefilter('ignore')
    values = compute_reference_values()
    if MPI.COMM_WORLD.rank == 0:
        with open(sys.argv[1], 'w') as f:
            json.dump(values, f)
