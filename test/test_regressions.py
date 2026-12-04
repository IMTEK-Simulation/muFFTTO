"""Regression tests for bugs found while documenting the library.

Each test pins down one fixed bug (see ``docs/known_issues.md``), so that it
cannot come back unnoticed.
"""
import warnings

import numpy as np
import pytest

from muFFTTO import discretization, domain
from muFFTTO import material_models
from muFFTTO import microstructure_library
from muFFTTO import solvers
from muFFTTO import solvers_nonlinear


def _make_discretization(problem_type, nb_pixels=(4, 5), domain_size=(1.0, 1.0),
                         element_type='linear_triangles'):
    cell = domain.PeriodicUnitCell(domain_size=list(domain_size), problem_type=problem_type)
    return domain.Discretization(cell=cell,
                                 nb_of_pixels_global=list(nb_pixels),
                                 discretization_type='finite_element',
                                 element_type=element_type)


# ---------------------------------------------------------------------------
# domain.py
# ---------------------------------------------------------------------------

def test_flux_field_uses_full_conductivity_matrix():
    """q_i = A_ij (E + grad T)_j also for a non-diagonal (anisotropic) A."""
    disc = _make_discretization('conductivity')
    rng = np.random.default_rng(0)

    A = np.array([[2.0, 0.7],
                  [0.3, 1.5]])  # deliberately non-diagonal (and non-symmetric)
    material = disc.get_material_data_size_field_mugrid(name='A_regression')
    material.s[...] = A[..., np.newaxis, np.newaxis, np.newaxis]

    temperature = disc.get_unknown_size_field(name='T_regression')
    temperature.s[...] = rng.random(temperature.s.shape)
    macro_gradient = disc.get_gradient_size_field(name='E_regression')
    disc.get_macro_gradient_field_mugrid(macro_gradient_ij=np.array([[1.0, -0.5]]),
                                         macro_gradient_field_ijqxyz=macro_gradient)

    flux = disc.get_gradient_size_field(name='q_regression')
    disc.get_flux_field_mugrid(material_data_field_ijqxyz=material,
                               temperature_field_inxyz=temperature,
                               macro_gradient_field_ijqxyz=macro_gradient,
                               output_flux_field_ijqxyz=flux)

    gradient = disc.get_gradient_size_field(name='g_regression')
    disc.apply_gradient_operator_mugrid(u_inxyz=temperature, grad_u_ijqxyz=gradient)
    total_gradient = gradient.s + macro_gradient.s
    expected = np.einsum('ij...,uj...->ui...', material.s, total_gradient)
    np.testing.assert_allclose(flux.s, expected, rtol=1e-12, atol=1e-12)


def test_green_preconditioner_inverts_regular_operator_with_zero_mode():
    """With a mass term K = B^T W B + c N^T W N is regular; invert_zero_mode=True
    must give its exact inverse, including the mean (k = 0) mode."""
    disc = _make_discretization('conductivity', nb_pixels=(6, 5), element_type='bilinear_rectangle')
    grad = disc.get_gradient_size_field(name='grad_regular_op')
    temp_q = disc.get_quad_field_scalar(name='temp_q_regular_op')
    temp_n = disc.get_unknown_size_field(name='temp_n_regular_op')

    def operator(input_field_inxyz, output_field_inxyz):
        disc.apply_gradient_operator_mugrid(u_inxyz=input_field_inxyz, grad_u_ijqxyz=grad)
        disc.apply_gradient_transposed_operator_mugrid(gradient_field_ijqxyz=grad,
                                                       div_u_fnxyz=output_field_inxyz)
        disc.apply_N_operator_mugrid(input_field_inxyz, temp_q)
        temp_q.s[...] *= 3.0
        disc.apply_N_transposed_operator_mugrid(quad_field_ijqxyz=temp_q, nodal_field_inxyz=temp_n)
        output_field_inxyz.s[...] += temp_n.s

    green = disc.get_preconditioner_Green_mugrid(reference_material_data_ijkl=None,
                                                 operator=operator, invert_zero_mode=True)
    x = disc.get_unknown_size_field(name='x_regular_op')
    Kx = disc.get_unknown_size_field(name='Kx_regular_op')
    MKx = disc.get_unknown_size_field(name='MKx_regular_op')
    x.s[...] = np.random.default_rng(1).random(x.s.shape) + 2.0  # nonzero mean
    operator(x, Kx)
    disc.apply_preconditioner_mugrid(preconditioner_Fourier_fnfnqks=green,
                                     input_nodal_field_fnxyz=Kx, output_nodal_field_fnxyz=MKx)
    np.testing.assert_allclose(MKx.s, x.s, rtol=1e-10, atol=1e-12)


def test_jacobi_diagonal_from_custom_operator_matches_material_data():
    """get_preconditioner_Jacobi_mugrid(operator=K) gives the same diag(K)^-1/2
    as the material-data path when K is the same system matrix."""
    disc = _make_discretization('elasticity', nb_pixels=(6, 4), element_type='bilinear_rectangle')
    material = disc.get_material_data_size_field_mugrid(name='C_jacobi_operator')
    C = material_models.get_elastic_material_tensor(dim=2, K=1.0, mu=0.5, kind='linear')
    scale = 1.0 + np.random.default_rng(2).random(material.s.shape[4:])  # heterogeneous
    material.s[...] = C[..., np.newaxis, np.newaxis, np.newaxis] * scale

    from_material = np.copy(disc.get_preconditioner_Jacobi_mugrid(
        material_data_field_ijklqxyz=material, formulation='small_strain').s)

    def operator(input_field_inxyz, output_field_inxyz):
        disc.apply_system_matrix_mugrid(material_data_field=material, input_field_inxyz=input_field_inxyz,
                                        output_field_inxyz=output_field_inxyz, formulation='small_strain')

    from_operator = disc.get_preconditioner_Jacobi_mugrid(operator=operator).s
    np.testing.assert_allclose(from_operator, from_material, rtol=1e-12)


def test_operators_reject_ndarray_with_type_error():
    """Passing a NumPy array instead of a muGrid field gives a clear TypeError."""
    disc = _make_discretization('conductivity')
    gradient = disc.get_gradient_size_field(name='g_ndarray_regression')
    with pytest.raises(TypeError, match='does not support ndarray'):
        disc.apply_gradient_operator_mugrid(u_inxyz=np.zeros((1, 1, 4, 5)),
                                            grad_u_ijqxyz=gradient)


def test_integrate_field_sums_all_spatial_axes_in_3d():
    rng = np.random.default_rng(1)
    field = rng.random((3, 3, 2, 4, 5, 6))  # [i, j, q, x, y, z]
    weights = np.array([0.25, 0.75])
    result = discretization.integrate_field(field, weights)
    assert result.shape == (3, 3)
    np.testing.assert_allclose(result, np.einsum('ijqxyz,q->ij', field, weights))


# ---------------------------------------------------------------------------
# solvers_nonlinear.py
# ---------------------------------------------------------------------------

def test_finite_strain_solver_starts_from_identity():
    """Homogeneous Neo-Hookean cell: F = I + H everywhere, P = P(I + H)."""
    disc = _make_discretization('elasticity', nb_pixels=(4, 4))
    lam, mu = 2.0, 1.0
    lam_field = disc.get_quad_field_scalar(name='lam_regression')
    mu_field = disc.get_quad_field_scalar(name='mu_regression')
    lam_field.s[...] = lam
    mu_field.s[...] = mu
    material = material_models.NeoHookean(discretization=disc,
                                          lam_1qxyz=lam_field,
                                          mu_1qxyz=mu_field,
                                          name='neo_hookean_regression')

    H = np.array([[0.02, 0.01],
                  [0.0, -0.01]])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        results = solvers_nonlinear.solve_finite_strain_newton_cg(
            discretization=disc, material=material, macro_gradient_ij=H,
            ninc=1, verbose=False)

    F = np.eye(2) + H
    F_field = results['total_strain_field'].s
    np.testing.assert_allclose(F_field, np.broadcast_to(F[:, :, None, None, None], F_field.shape),
                               atol=1e-10)

    # analytical first Piola-Kirchhoff stress of the Neo-Hookean model
    F_inv_T = np.linalg.inv(F).T
    P = lam * np.log(np.linalg.det(F)) * F_inv_T + mu * (F - F_inv_T)
    stress = results['stress_field'].s
    np.testing.assert_allclose(stress, np.broadcast_to(P[:, :, None, None, None], stress.shape),
                               atol=1e-10)


# ---------------------------------------------------------------------------
# solvers.py
# ---------------------------------------------------------------------------

def _diagonal_system(disc, scale):
    """SPD diagonal system A x = b with exact solution x = 1 and b = scale * a."""
    rng = np.random.default_rng(2)
    diagonal = rng.uniform(1.0, 5.0, disc.get_unknown_size_field(name='d_reg').s.shape)
    b = disc.get_unknown_size_field(name='b_reg')
    x = disc.get_unknown_size_field(name='x_reg')
    b.s[...] = scale * diagonal
    x.s[...] = 0.0

    def hessp(p, Ap):
        Ap.s[...] = diagonal * p.s

    def precond(r, z):
        z.s[...] = r.s

    return b, x, hessp, precond


def test_cg_relative_tolerance_ignores_absolute_scale():
    """The energy test is relative: a tiny right-hand side must still be solved accurately."""
    disc = _make_discretization('conductivity')
    scale = 1e-12
    b, x, hessp, precond = _diagonal_system(disc, scale)
    x, _ = solvers.conjugate_gradients(disc.communicator, disc.field_collection, hessp, b, x, precond, tol=1e-8)
    np.testing.assert_allclose(x.s, scale, rtol=1e-6)


def test_findS_accepts_lists():
    curve = [10.0, 4.0, 1.0, 0.5]
    Delta = [6.0, 3.0, 0.5, 0.5]
    S = solvers.findS(curve, Delta, 1)
    assert S == pytest.approx(max(c / d for c, d in zip(curve[:-1], Delta[:-1])))


# ---------------------------------------------------------------------------
# material_models.py
# ---------------------------------------------------------------------------

def test_orthotropic_tensor_matches_inverted_compliance():
    """Reduced (plane-stress) orthotropic stiffness = inverse of the compliance."""
    E1, E2, G12, nu12 = 10.0, 2.0, 1.5, 0.3
    C = material_models.get_orthotropic_stiffness_tensor_plane_stress(E1, E2, G12, nu12)
    compliance = np.array([[1 / E1, -nu12 / E1],
                           [-nu12 / E1, 1 / E2]])
    stiffness = np.linalg.inv(compliance)
    np.testing.assert_allclose(C[0, 0, 0, 0], stiffness[0, 0])
    np.testing.assert_allclose(C[1, 1, 1, 1], stiffness[1, 1])
    np.testing.assert_allclose(C[0, 0, 1, 1], stiffness[0, 1])
    np.testing.assert_allclose(C[1, 1, 0, 0], stiffness[1, 0])
    np.testing.assert_allclose(C[0, 1, 0, 1], G12)


def test_orthotropic_plane_strain_is_the_in_plane_block_of_the_3d_stiffness():
    """Isotropic constants: lambda + 2 mu and lambda; the plane-constants-only call raises (it used to return plane
    stress); an orthotropic material: stiffer than plane stress, and C11 - C12^2 / C22 = 1 / S11 of the plane block."""
    E, nu = 3.0, 0.25
    lam, mu = material_models.get_lame_parameters(E, nu)
    C = material_models.get_orthotropic_stiffness_tensor_plane_strain(E, E, mu, nu, E3=E, nu13=nu, nu23=nu)
    np.testing.assert_allclose([C[0, 0, 0, 0], C[1, 1, 1, 1], C[0, 0, 1, 1], C[0, 1, 0, 1]],
                               [lam + 2 * mu, lam + 2 * mu, lam, mu])
    with pytest.raises(TypeError, match='plane_stress'):
        material_models.get_orthotropic_stiffness_tensor_plane_strain(E, E, mu, nu)
    strain = material_models.get_orthotropic_stiffness_tensor_plane_strain(10.0, 2.0, 1.5, 0.3, E3=4.0, nu13=0.2,
                                                                          nu23=0.35)
    stress = material_models.get_orthotropic_stiffness_tensor_plane_stress(10.0, 2.0, 1.5, 0.3)
    assert strain[0, 0, 0, 0] > stress[0, 0, 0, 0] and strain[1, 1, 1, 1] > stress[1, 1, 1, 1]


def test_lame_parameters_from_bulk_and_shear_use_the_3d_bulk_modulus():
    """K, G of (E, nu) give the Lame parameters of (E, nu) in 2D (plane strain) and 3D, and the same tensor as
    get_elastic_material_tensor."""
    E, nu = 1.0, 0.2
    K, G = material_models.get_bulk_and_shear_modulus(E, nu)
    for dim in (2, 3):
        lam, mu = material_models.get_lame_parameters_from_bulk_and_shear(K, G, dim)
        np.testing.assert_allclose((lam, mu), material_models.get_lame_parameters(E, nu))
        np.testing.assert_allclose(material_models.get_elastic_tensor_from_lame(dim, lam, mu),
                                   material_models.get_elastic_material_tensor(dim, K, G))


def test_voigt_notation_rejects_unsupported_dimension():
    with pytest.raises(ValueError):
        material_models.compute_Voigt_notation_4order(np.ones((1, 1, 1, 1)))


# ---------------------------------------------------------------------------
# microstructure_library.py / visualization_utils.py
# ---------------------------------------------------------------------------

def test_unimplemented_geometry_name_is_rejected():
    nb_voxels = np.array([4, 4])
    coordinates = np.asarray(np.meshgrid(*[np.arange(n) / n for n in nb_voxels], indexing='ij'))
    with pytest.raises(ValueError):
        microstructure_library.get_geometry(nb_voxels=nb_voxels,
                                            microstructure_name='uniform_x1',
                                            coordinates=coordinates)


def test_visualize_voxels_with_given_figure():
    import matplotlib.pyplot as plt
    from muFFTTO import visualization_utils
    figure = plt.figure()
    fig, ax = visualization_utils.visualize_voxels(np.ones((2, 2, 2)), figure=figure)
    assert fig is figure
    plt.close(fig)


@pytest.mark.parametrize('problem_type', ['conductivity', 'elasticity'])
def test_jacobi_diagonal_covers_all_nodes_of_q2(problem_type):
    """Q2 has 4 nodes per pixel: every node type gets its own diagonal entry
    (previously only node 0 was filled and the other three were zero)."""
    disc = domain.Discretization(cell=domain.PeriodicUnitCell(domain_size=[1.0, 1.0], problem_type=problem_type),
                                 nb_of_pixels_global=[6, 4], discretization_type='finite_element',
                                 element_type='biquadratic_rectangle')
    dim = 2
    if problem_type == 'conductivity':
        material = np.eye(dim)
    else:
        material = material_models.get_elastic_material_tensor(dim=dim, K=1.0, mu=0.5, kind='linear')
    material_field = disc.get_material_data_size_field_mugrid(name='q2_jacobi_material')
    material_field.s[...] = np.broadcast_to(material[(...,) + (np.newaxis,) * 3], material_field.s.shape)
    material_field.s[..., 1, 2] *= 5.0      # heterogeneous
    jacobi = disc.get_preconditioner_Jacobi_mugrid(material_data_field_ijklqxyz=material_field)

    unit = disc.get_unknown_size_field(name='q2_jacobi_unit')
    response = disc.get_unknown_size_field(name='q2_jacobi_response')
    for index in np.ndindex(*unit.s.shape):
        if index[2:] not in ((0, 0), (1, 2), (5, 3)):
            continue
        unit.s[...] = 0.0
        unit.s[index] = 1.0
        disc.apply_system_matrix_mugrid(material_data_field=material_field, input_field_inxyz=unit,
                                        output_field_inxyz=response)
        assert jacobi.s[index] == pytest.approx(response.s[index] ** -0.5, rel=1e-12), index


def test_global_reduction_whole_array_and_along_axes():
    """Discretization.mpi_reduction: global scalar for a whole array, elementwise result along axes."""
    disc = _make_discretization('conductivity')
    a = np.arange(24.0).reshape(2, 3, 4)
    size = disc.communicator.size
    assert disc.mpi_reduction.sum(a) == pytest.approx(size * a.sum())
    np.testing.assert_allclose(disc.mpi_reduction.sum(a, axis=(1, 2)), size * a.sum(axis=(1, 2)))
    assert disc.mpi_reduction.max(a) == pytest.approx(a.max())
    np.testing.assert_allclose(disc.mpi_reduction.min(a, axis=0), a.min(axis=0))
