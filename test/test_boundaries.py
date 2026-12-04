"""
Tests of bodies with faces that are not periodic (:class:`muFFTTO.domain.Domain`): the void frame, the faces, the
clamps and forces (:mod:`muFFTTO.constraints`) and the corrected Green preconditioner
(:class:`muFFTTO.preconditioners.CorrectedGreen`).
"""
import json
import os
import subprocess
import sys
import warnings

import numpy as np
import pytest
from mpi4py import MPI

from muFFTTO import constraints, domain, material_models, preconditioners, solvers
from muFFTTO.material_data import ScaledMaterial
from muFFTTO.tensor_operations import to_host

try:
    import cupy
    cupy.cuda.runtime.getDeviceCount()
    HAS_GPU = True
except Exception:  # no cupy or no GPU
    cupy, HAS_GPU = None, False

ELEMENT = {2: 'bilinear_rectangle', 3: 'trilinear_hexahedron'}


def isotropic(dim, E=1.0, poisson=0.3):
    lam, mu = material_models.get_lame_parameters(E=E, poisson=poisson)
    return material_models.get_elastic_tensor_from_lame(dim=dim, lam=lam, mu=mu)


def body_discretization(size, boundaries, nb_pixels, problem='elasticity', void_thickness=0.1, element=None,
                        device='cpu', grid='regular'):
    body = domain.Domain(size, problem, boundaries=boundaries, void_thickness=void_thickness)
    return domain.Discretization(body, nb_of_pixels_global=nb_pixels, device=device,
                                 element_type=element or ELEMENT[len(size)], grid=grid)


def distort_keeping_faces_planar(disc, amplitude=0.25):
    """Move the nodes of an adapted grid smoothly: inside the body in every direction, on a face only within the face
    (the component normal to it is zero there); the frame moves with the faces. Returns the vertex coordinates."""
    X = disc.grid.regular_vertex_coordinates()
    dim = disc.domain_dimension
    shape = (dim,) + (1,) * dim
    size = np.reshape(disc.domain.domain_size, shape)
    s = np.clip((X - np.reshape(disc.body_origin, shape)) / size, 0.0, 1.0)     # position in the body, 0..1
    x = X.copy()
    for axis in range(dim):
        bulge = np.prod([1 + 0.5 * np.cos(np.pi * s[other]) for other in range(dim) if other != axis], axis=0)
        x[axis] += amplitude * size[axis, 0] / np.pi * np.sin(np.pi * s[axis]) * bulge
    return x


def solid_material(disc, C, scale=None):
    """C on the pixels of the body (times ``scale(position)`` if given), void elsewhere."""
    xp = cupy if disc.device == 'gpu' else np
    s = disc.get_quad_field_scalar(name='solid')
    s.s[...] = 0.0
    body = disc.body_pixel_mask()
    values = np.ones(body.shape) if scale is None else scale(np.asarray(disc.fft.coords))
    s.s[..., xp.asarray(body)] = xp.asarray(values[body])
    return ScaledMaterial([(s, C)])


def solve(disc, material, C_ref, bc, forces, preconditioner='corrected', tol=1e-8, **options):
    """Q K Q u = Q f - Q K P(u_D) by CG; returns u (with the prescribed values), the iterations, the
    preconditioner."""
    formulation = 'small_strain' if disc.cell.problem_type == 'elasticity' else None

    def K(x, Kx):
        disc.apply_system_matrix_mugrid(material, x, Kx, formulation=formulation)

    rhs, u = disc.get_unknown_size_field(name='rhs'), disc.get_unknown_size_field(name='u')
    rhs.s[...] = forces.s
    bc.apply_to_rhs(rhs, K)
    u.s[...] = 0.0
    if preconditioner == 'corrected':
        M = preconditioners.CorrectedGreen(disc, C_ref, bc, formulation=formulation, **options)
        apply = M.apply
    else:
        M = preconditioners.Green(disc, C_ref, formulation=formulation)
        apply = bc.project_preconditioner(M.apply)
    _, info = solvers.conjugate_gradients(disc.communicator, disc.field_collection, bc.project_operator(K), rhs, u,
                                          apply, tol=tol, maxiter=5000)
    assert info['converged']
    bc.impose_prescribed_values(u)
    return u, info['iterations'], M


def global_sum(disc, array):
    return float(disc.mpi_reduction.sum(np.asarray(float(np.sum(to_host(array))))))


# ---------------------------------------------------------------------------
# Domain and the void frame
# ---------------------------------------------------------------------------
def test_domain_boundaries_and_defaults():
    body = domain.Domain([1.0, 0.2], 'elasticity', boundaries={'left': 'clamped'}, void_thickness=0.05)
    assert body.boundaries == {'left': 'clamped', 'right': 'free', 'bottom': 'periodic', 'top': 'periodic'}
    assert body.periodic_axes == [1]
    periodic = domain.Domain([1.0, 1.0, 1.0], 'conductivity')
    assert set(periodic.boundaries.values()) == {'periodic'} and periodic.periodic_axes == [0, 1, 2]
    assert domain.PeriodicUnitCell(domain_size=[1, 1]).periodic_axes == [0, 1]


@pytest.mark.parametrize('kwargs, message', [
    (dict(boundaries={'front': 'free'}), 'Unknown face'),
    (dict(boundaries={'left': 'glued'}), 'Unknown boundary'),
    (dict(boundaries={'left': 'periodic', 'right': 'free'}), 'both faces of an axis'),
    (dict(boundaries={'left': 'free'}), 'void_thickness'),
    (dict(boundaries={'left': 'sliding'}, void_thickness=0.1, problem_type='conductivity'), 'sliding'),
])
def test_domain_rejects_invalid_boundaries(kwargs, message):
    kwargs.setdefault('problem_type', 'elasticity')
    with pytest.raises(ValueError, match=message):
        domain.Domain([1.0, 0.5], **kwargs)


def test_void_frame_of_physical_thickness():
    """The frame has ceil(t / h) (at least one) pixels on both sides of every axis that is not periodic."""
    disc = body_discretization([1.0, 0.2], {'left': 'clamped', 'bottom': 'free'}, (40, 8), void_thickness=0.06)
    assert disc.nb_body_pixels == (40, 8) and disc.body_pixel_offset == (3, 3)
    assert disc.nb_of_pixels_global == (46, 14)
    np.testing.assert_allclose(disc.pixel_size, [0.025, 0.025])
    np.testing.assert_allclose(disc.body_origin, [0.075, 0.075])
    np.testing.assert_allclose(disc.cell.domain_size, [1.15, 0.35])
    assert disc.body_pixel_mask().sum() == 40 * 8
    thin = body_discretization([1.0, 0.2], {'bottom': 'free'}, (40, 8), void_thickness=1e-3)   # periodic in x
    assert thin.nb_of_pixels_global == (40, 10) and thin.body_pixel_offset == (0, 1)
    cell = domain.PeriodicUnitCell(domain_size=[1.0, 0.2], problem_type='elasticity')
    periodic = domain.Discretization(cell, nb_of_pixels_global=(40, 8), element_type='bilinear_rectangle')
    assert periodic.cell is cell and periodic.domain is cell and periodic.body_pixel_offset == (0, 0)


def test_face_node_masks():
    disc = body_discretization([0.6, 0.4, 0.2], {'left': 'clamped', 'bottom': 'free', 'back': 'free'}, (6, 4, 2),
                               void_thickness=0.1)
    assert disc.nb_of_pixels_global == (8, 6, 4)
    assert disc.face_node_mask('left').sum() == 5 * 3                 # the face of the body, edges included
    assert disc.face_node_mask('left', through_void=True).sum() == 6 * 4      # the whole grid plane
    assert disc.face_node_mask('top').sum() == 7 * 3
    layer = body_discretization([1.0, 0.2], {'bottom': 'clamped', 'top': 'free'}, (10, 2))
    assert layer.face_node_mask('bottom').sum() == 10                  # periodic in x: the whole line
    with pytest.raises(ValueError, match='periodic'):
        layer.face_node_mask('left')


# ---------------------------------------------------------------------------
# clamps and forces
# ---------------------------------------------------------------------------
def test_boundary_constraints_fix_the_planes_of_the_faces():
    disc = body_discretization([0.6, 0.4], {'left': 'clamped', 'bottom': 'sliding'}, (6, 4), void_thickness=0.1)
    nx, ny = disc.nb_of_pixels_global
    bc = disc.boundary_constraints(prescribed={'left': [0.01, -0.02], 'bottom': 0.03})
    assert bc.nb_constrained_dofs == 2 * ny + nx - 1                  # sliding: the normal (y) component only
    values = np.zeros(bc._shape)
    values[bc._indices] = to_host(bc.prescribed_values)
    left, bottom = disc.face_node_mask('left', True)[0], disc.face_node_mask('bottom', True)[0]
    np.testing.assert_allclose(values[0, 0][left], 0.01)
    np.testing.assert_allclose(values[1, 0][left & ~bottom], -0.02)
    np.testing.assert_allclose(values[1, 0][bottom], 0.03)            # the later face wins at the shared node
    assert not values[0, 0][bottom & ~left].any()
    with pytest.raises(ValueError, match='no clamped'):
        body_discretization([1.0, 0.2], {'left': 'free'}, (10, 2)).boundary_constraints()
    with pytest.raises(ValueError, match='prescribed'):
        disc.boundary_constraints(prescribed={'right': 0.1})


@pytest.mark.parametrize('size, boundaries, nb_pixels', [
    ([1.0, 0.2], {'left': 'clamped', 'bottom': 'free'}, (10, 4)),
    ([1.0, 0.2], {'left': 'clamped'}, (10, 4)),                       # periodic in y
    ([0.5, 0.2, 0.3], {'left': 'clamped', 'bottom': 'free', 'back': 'free'}, (5, 2, 3)),
])
def test_boundary_forces_are_traction_times_area(size, boundaries, nb_pixels):
    disc = body_discretization(size, boundaries, nb_pixels)
    traction = np.arange(1.0, len(size) + 1)
    forces = disc.boundary_forces({'right': traction})
    area = np.prod(size[1:])
    np.testing.assert_allclose([global_sum(disc, forces.s[c]) for c in range(len(size))], traction * area)
    on_face = disc.face_node_mask('right')[0]
    assert not to_host(forces.s)[:, 0][:, ~on_face].any()
    with pytest.raises(ValueError, match='free or sliding'):
        disc.boundary_forces({'left': traction})


def test_domain_api_reproduces_the_hand_built_cantilever():
    """examples/homogenization/constrained_nodes/example_2D_elasticity_beam.py (smaller): the beam in a cell padded
    with vacuum by hand, its bottom beam nodes clamped, against the Domain API, whose clamp runs through the void."""
    h, beam, vacuum = 1 / 16, (4, 16), 3
    force = np.array([1e-4, 0.0])
    C = isotropic(2, poisson=0.2)
    cell = domain.PeriodicUnitCell(domain_size=[(beam[0] + 2 * vacuum) * h, (beam[1] + 2 * vacuum) * h],
                                   problem_type='elasticity')
    by_hand = domain.Discretization(cell, nb_of_pixels_global=(beam[0] + 2 * vacuum, beam[1] + 2 * vacuum),
                                    element_type='bilinear_rectangle')
    ix, iy = np.asarray(by_hand.fft.icoords)
    in_x = (ix >= vacuum) & (ix <= vacuum + beam[0])
    solid = ScaledMaterial([(by_hand.get_quad_field_scalar(name='solid'), C)])
    solid.terms[0][0].s[...] = ((ix >= vacuum) & (ix < vacuum + beam[0]) & (iy >= vacuum)
                                & (iy < vacuum + beam[1]))[np.newaxis, np.newaxis, np.newaxis]
    clamp = by_hand.get_displacement_sized_field(name='clamp')
    clamp.s[...] = 0
    clamp.s[:, 0, in_x & (iy == vacuum)] = 1
    top = in_x & (iy == vacuum + beam[1])
    forces = by_hand.get_unknown_size_field(name='forces')
    forces.s[...] = 0.0
    weights = np.where((ix == vacuum) | (ix == vacuum + beam[0]), 0.5, 1.0) / beam[0]
    for c in range(2):
        forces.s[c, 0, top] = force[c] * weights[top]
    u_hand, its_hand, _ = solve(by_hand, solid, C, constraints.NodalConstraints.from_mask(by_hand, clamp), forces,
                                preconditioner='projected')

    disc = body_discretization([beam[0] * h, beam[1] * h], {'bottom': 'clamped', 'left': 'free'}, beam,
                               void_thickness=vacuum * h)
    assert disc.nb_of_pixels_global == by_hand.nb_of_pixels_global
    u, its, _ = solve(disc, solid_material(disc, C), C, disc.boundary_constraints(),
                      disc.boundary_forces({'top': force / (beam[0] * h)}), preconditioner='projected')
    body_nodes = (ix >= vacuum) & (ix <= vacuum + beam[0]) & (iy >= vacuum) & (iy <= vacuum + beam[1])
    np.testing.assert_allclose(u.s[:, 0, body_nodes], u_hand.s[:, 0, body_nodes], rtol=0,
                               atol=1e-12 * np.abs(u_hand.s).max())
    assert abs(its - its_hand) <= 1


def test_cantilever_deflection_against_beam_theory():
    """Tip deflection of a cantilever (L/H = 8, plane strain) against Timoshenko's beam theory."""
    L, H, P = 1.0, 0.125, -1e-4
    poisson = 0.2
    disc = body_discretization([L, H], {'left': 'clamped', 'bottom': 'free'}, (128, 16), void_thickness=0.0625)
    C = isotropic(2, poisson=poisson)
    u, _, _ = solve(disc, solid_material(disc, C), C, disc.boundary_constraints(),
                    disc.boundary_forces({'right': [0.0, P / H]}), tol=1e-10)
    right = disc.face_node_mask('right')[0]
    tip = global_sum(disc, u.s[1, 0][right]) / global_sum(disc, right)
    E_plane_strain = 1.0 / (1 - poisson ** 2)
    shear_modulus = 1.0 / (2 * (1 + poisson))
    timoshenko = P * L ** 3 / (3 * E_plane_strain * H ** 3 / 12) + P * L / (5 / 6 * shear_modulus * H)
    assert tip / timoshenko == pytest.approx(1.0, abs=0.02)


# ---------------------------------------------------------------------------
# corrected Green
# ---------------------------------------------------------------------------
EXACTNESS_CASES = [  # (problem, size, nb_pixels, boundaries, element, solver, tolerance)
    ('elasticity', [1.0, 0.2], (20, 4), {'left': 'clamped', 'bottom': 'free'}, None, 'auto', 1e-12),
    ('elasticity', [1.0, 0.2], (20, 4), {'left': 'clamped', 'bottom': 'free'}, None, 'dense', 1e-12),
    ('elasticity', [1.0, 0.2], (20, 4), {'left': 'clamped', 'bottom': 'free'}, None, 'cg', 1e-7),
    ('elasticity', [1.0, 0.2], (20, 4), {'left': 'clamped', 'right': 'clamped', 'bottom': 'free'}, None, 'auto', 1e-12),
    ('elasticity', [0.6, 0.4], (12, 8), {'left': 'clamped', 'bottom': 'clamped'}, None, 'auto', 1e-5),
    ('elasticity', [0.6, 0.4], (12, 8), {'left': 'clamped', 'bottom': 'clamped'}, None, 'dense', 1e-12),
    ('elasticity', [0.6, 0.4], (12, 8), {'left': 'clamped', 'bottom': 'sliding'}, 'linear_triangles', 'auto', 1e-5),
    ('elasticity', [0.6, 0.4], (12, 8), {'bottom': 'clamped', 'top': 'free'}, 'linear_triangles', 'auto', 1e-12),
    ('elasticity', [0.6, 0.4], (6, 4), {'left': 'clamped', 'bottom': 'free'}, 'biquadratic_rectangle', 'auto', 1e-12),
    ('conductivity', [0.6, 0.4], (12, 8), {'left': 'clamped', 'bottom': 'clamped'}, None, 'auto', 1e-5),
    ('conductivity', [0.6, 0.4], (12, 8), {'left': 'clamped', 'bottom': 'free'}, None, 'auto', 1e-12),
    ('elasticity', [0.4, 0.2, 0.2], (8, 4, 4), {'left': 'clamped', 'bottom': 'free', 'back': 'free'}, None, 'auto',
     1e-12),
    ('elasticity', [0.4, 0.3, 0.2], (6, 4, 4), {'left': 'clamped', 'bottom': 'clamped', 'back': 'clamped'}, None,
     'auto', 1e-5),
]


@pytest.mark.parametrize('problem, size, nb_pixels, boundaries, element, solver, tolerance', EXACTNESS_CASES)
def test_corrected_green_inverts_the_constrained_reference_problem(problem, size, nb_pixels, boundaries, element,
                                                                     solver, tolerance):
    """C = C_ref everywhere (the void frame too): M Q K_ref Q x = x for every free x, exact for one family of planes
    and the dense solve, to the inner tolerance for an inner (P)CG."""
    dim = len(size)
    disc = body_discretization(size, boundaries, nb_pixels, problem=problem, element=element)
    C = isotropic(dim) if problem == 'elasticity' else np.eye(dim) * 1.3 + 0.2 * (1 - np.eye(dim))
    formulation = 'small_strain' if problem == 'elasticity' else None
    material = disc.get_material_data_size_field_mugrid(name='C_ref')
    material.s[...] = C.reshape(C.shape + (1,) * (dim + 1))
    bc = disc.boundary_constraints()
    x, Kx, z = (disc.get_unknown_size_field(name=name) for name in ('x', 'Kx', 'z'))
    x.s[...] = np.random.default_rng(0).normal(size=x.s.shape)
    bc.apply_free_node_projection(x)
    bc.project_operator(lambda v, Kv: disc.apply_system_matrix_mugrid(material, v, Kv, formulation=formulation))(x, Kx)
    M = preconditioners.CorrectedGreen(disc, C, bc, formulation=formulation, solver=solver)
    assert M.solver == ('planes' if solver == 'auto' and element != 'biquadratic_rectangle' else
                        'dense' if solver == 'auto' else solver)
    M.apply(Kx, z)
    np.testing.assert_allclose(z.s, x.s, rtol=0, atol=tolerance * np.abs(x.s).max())


def test_corrected_green_bounds_the_spectrum_by_one():
    """C <= C_ref (void and a softer phase): the largest eigenvalue of the preconditioned system is at most 1 (the
    power iteration approaches it from below; the projected Green exceeds 1)."""
    disc = body_discretization([1.0, 0.2], {'left': 'clamped', 'bottom': 'free'}, (40, 8))
    C = isotropic(2)
    material = solid_material(disc, C, scale=lambda X: 0.55 + 0.45 * np.cos(2 * np.pi * X[0]))
    bc = disc.boundary_constraints()

    def K(v, Kv):
        disc.apply_system_matrix_mugrid(material, v, Kv, formulation='small_strain')

    estimates = {}
    for kind in ('corrected', 'projected'):
        if kind == 'corrected':
            M = preconditioners.CorrectedGreen(disc, C, bc, formulation='small_strain').apply
        else:
            M = bc.project_preconditioner(preconditioners.Green(disc, C, formulation='small_strain').apply)
        v, Kv, MKv = (disc.get_unknown_size_field(name=name) for name in ('v', 'Kv', 'MKv'))
        v.s[...] = np.random.default_rng(1).normal(size=v.s.shape)
        bc.apply_free_node_projection(v)
        for _ in range(60):                     # power iteration on M K (M-symmetric): Rayleigh quotient in K
            bc.project_operator(K)(v, Kv)
            M(Kv, MKv)
            estimate = np.sum(MKv.s * Kv.s) / np.sum(v.s * Kv.s)
            v.s[...] = MKv.s / np.linalg.norm(MKv.s)
        estimates[kind] = estimate
    assert estimates['corrected'] <= 1.0 + 1e-10
    assert estimates['projected'] > 1.5


@pytest.mark.parametrize('dim, sizes', [(2, (8, 16, 32)), (3, (4, 8))])
def test_corrected_green_is_mesh_independent(dim, sizes):
    """Cantilever: the corrected Green needs the same number of iterations on every grid and fewer than the projected
    Green, whose count grows; both give the same solution."""
    size = [1.0, 0.2, 0.2][:dim]
    boundaries = {'left': 'clamped', 'bottom': 'free', 'back': 'free'} if dim == 3 else {'left': 'clamped',
                                                                                          'bottom': 'free'}
    C = isotropic(dim)
    traction = np.zeros(dim)
    traction[1] = -1e-3
    iterations = {'corrected': [], 'projected': []}
    for n_H in sizes:
        disc = body_discretization(size, boundaries, tuple(int(round(L / 0.2 * n_H)) for L in size))
        material, bc, forces = solid_material(disc, C), disc.boundary_constraints(), disc.boundary_forces(
            {'right': traction})
        compliance = {}
        for kind in iterations:
            u, its, _ = solve(disc, material, C, bc, forces, preconditioner=kind, tol=1e-6)
            iterations[kind].append(its)
            compliance[kind] = global_sum(disc, forces.s * u.s)
        assert compliance['corrected'] == pytest.approx(compliance['projected'], rel=1e-5)
    assert max(iterations['corrected']) - min(iterations['corrected']) <= 3
    assert all(c < p for c, p in zip(iterations['corrected'], iterations['projected']))
    assert iterations['projected'][-1] > iterations['projected'][0] + 5


def test_corrected_green_with_constraints_of_single_nodes():
    """A pin and a roller (three dofs that only remove the rigid motion), given as a NodalConstraints: the dense
    capacitance solve, exact for the reference."""
    cell = domain.PeriodicUnitCell(domain_size=[1.0, 0.5], problem_type='elasticity')
    disc = domain.Discretization(cell, nb_of_pixels_global=(16, 8), element_type='bilinear_rectangle')
    C = isotropic(2)
    bc = constraints.NodalConstraints(disc, [[0, 0, 2, 3], [1, 0, 2, 3], [1, 0, 12, 3]])
    M = preconditioners.CorrectedGreen(disc, C, bc, formulation='small_strain')
    assert M.solver == 'dense' and M.nb_fixed == 3
    material = disc.get_material_data_size_field_mugrid(name='C_ref')
    material.s[...] = C[..., np.newaxis, np.newaxis, np.newaxis]
    x, Kx, z = (disc.get_unknown_size_field(name=name) for name in ('x', 'Kx', 'z'))
    x.s[...] = np.random.default_rng(2).normal(size=x.s.shape)
    bc.apply_free_node_projection(x)
    bc.project_operator(lambda v, Kv: disc.apply_system_matrix_mugrid(material, v, Kv,
                                                                       formulation='small_strain'))(x, Kx)
    M.apply(Kx, z)
    np.testing.assert_allclose(z.s, x.s, rtol=0, atol=1e-11 * np.abs(x.s).max())


def test_corrected_green_rejects_bad_input():
    disc = body_discretization([1.0, 0.2], {'left': 'free', 'bottom': 'free'}, (10, 2))
    shape = tuple(disc.unknown_size)
    no_dofs = constraints.NodalConstraints.from_mask(disc, np.zeros(shape, dtype=bool))
    with pytest.raises(ValueError, match='prescribed dofs'):
        preconditioners.CorrectedGreen(disc, isotropic(2), no_dofs, formulation='small_strain')
    single = constraints.NodalConstraints(disc, [[0, 0, 2, 1], [1, 0, 2, 1]])
    with pytest.raises(ValueError, match='planes'):
        preconditioners.CorrectedGreen(disc, isotropic(2), single, formulation='small_strain', solver='planes')


@pytest.mark.parametrize('size, nb_pixels, boundaries, tolerance', [
    ([1.0, 0.5], (16, 8), {'bottom': 'clamped', 'top': 'free'}, 1e-11),            # one family + nodes: exact
    ([0.6, 0.4], (12, 8), {'left': 'clamped', 'bottom': 'clamped'}, 1e-5),          # two families + nodes: PCG
    ([0.6, 0.4, 0.3], (6, 4, 3), {'bottom': 'clamped', 'top': 'free'}, 1e-11),      # 3D, one family + nodes
])
def test_corrected_green_with_planes_and_further_nodes(size, nb_pixels, boundaries, tolerance):
    """Clamped planes and further fixed dofs (the vertical displacement of some nodes of the top face, like the nodes
    in contact with an obstacle): the planes keep their FFT solve, the further dofs a Schur complement, and the
    corrected Green is still the inverse of the constrained reference problem."""
    dim = len(size)
    disc = body_discretization(size, boundaries, nb_pixels)
    C = isotropic(dim)
    material = disc.get_material_data_size_field_mugrid(name='C_ref')
    material.s[...] = C.reshape(C.shape + (1,) * (dim + 1))
    top = disc.face_node_mask('top')
    position = np.asarray(disc.fft.icoords)
    contact = np.zeros(disc.unknown_size, dtype=bool)
    contact[1] = top & (np.abs(position[0] - nb_pixels[0] // 2) <= 2)[np.newaxis]
    bc = disc.boundary_constraints(extra_mask=contact, extra_values=-0.01)
    M = preconditioners.CorrectedGreen(disc, C, bc, formulation='small_strain')
    assert M.solver == 'planes' and M.nb_extra == int(global_sum(disc, contact))
    x, Kx, z = (disc.get_unknown_size_field(name=name) for name in ('x', 'Kx', 'z'))
    x.s[...] = np.random.default_rng(1).normal(size=x.s.shape)
    bc.apply_free_node_projection(x)
    bc.project_operator(lambda v, Kv: disc.apply_system_matrix_mugrid(material, v, Kv, formulation='small_strain'))(
        x, Kx)
    M.apply(Kx, z)
    np.testing.assert_allclose(z.s, x.s, rtol=0, atol=tolerance * np.abs(x.s).max())


def test_extra_dofs_void_nodes_reactions_and_fixed_unknowns():
    """boundary_constraints with further prescribed dofs (they win over a face) and with the void nodes fixed; the
    reactions balance the applied forces; fixed_unknowns lets a direct solver factorize the free part of K."""
    from muFFTTO import direct_solvers, sparse_assembly
    disc = body_discretization([1.0, 0.25], {'left': 'clamped', 'bottom': 'free'}, (16, 4), void_thickness=0.125)
    shape = tuple(disc.unknown_size)
    corner = np.zeros(shape, dtype=bool)
    corner[0][disc.face_node_mask('left') & disc.face_node_mask('bottom')] = True        # a node of the clamp
    bc = disc.boundary_constraints(prescribed={'left': [0.0, 0.0]}, extra_mask=corner, extra_values=0.02)
    values = np.zeros(shape)
    values[bc._indices] = to_host(bc.prescribed_values)
    assert values[corner].min() == 0.02                                                   # the extra value wins
    free_body = body_discretization([1.0, 0.2], {'left': 'free'}, (10, 2))
    with pytest.raises(ValueError, match='no clamped'):
        free_body.boundary_constraints()
    pinned = np.zeros(tuple(free_body.unknown_size), dtype=bool)
    pinned[(slice(None), 0) + tuple(free_body.body_pixel_offset)] = True                  # one node, both components
    assert free_body.boundary_constraints(extra_mask=pinned).nb_constrained_dofs == 2
    # the void nodes: no node of the body, all nodes that touch no body pixel
    void = disc.void_node_mask()
    nx, ny = disc.nb_of_pixels_global
    assert void.sum() == nx * ny - 17 * 5 and not (void & disc.face_node_mask('left', through_void=False)).any()
    # reactions: the clamp carries the traction on the right face
    C = isotropic(2)
    material = solid_material(disc, C)
    bc = disc.boundary_constraints()
    forces = disc.boundary_forces({'right': [0.0, -1e-3]})
    u, _, _ = solve(disc, material, C, bc, forces, tol=1e-10)

    def K(v, Kv):
        disc.apply_system_matrix_mugrid(material, v, Kv, formulation='small_strain')

    reactions = bc.reactions(K, u, forces)
    np.testing.assert_allclose([global_sum(disc, reactions.s[c]) for c in range(2)], [0.0, 1e-3 * 0.25], atol=1e-10)
    # a direct solver: singular with free void nodes, positive definite with them fixed
    tangent = sparse_assembly.SparseAssembly(disc).assemble(
        lambda dG: np.einsum('ijkl,klq...->ijq...', C, 0.5 * (dG + np.swapaxes(dG, 0, 1)))
        * to_host(material.terms[0][0].s)[0])
    for fix_void, regular in ((False, False), (True, True)):
        fixed = disc.boundary_constraints(fix_void_nodes=fix_void).fixed_unknowns
        free = np.setdiff1d(np.arange(tangent.shape[0]), fixed)
        solver = direct_solvers.symmetric_solver('scipy')
        negative = solver.factorise(tangent[free][:, free])
        assert (negative == 0) == regular


# ---------------------------------------------------------------------------
# faces of adapted grids
# ---------------------------------------------------------------------------
def test_forces_on_an_adapted_grid_integrate_over_the_physical_face():
    """2D: the top face graded along itself (planar) and then bent (a parabola); a linear traction t(x) is integrated
    exactly over the segments between the moved nodes."""
    size, nb = [1.0, 0.5], (16, 8)
    disc = body_discretization(size, {'bottom': 'clamped', 'top': 'free'}, nb, grid='adapted', void_thickness=0.1)
    X = disc.grid.regular_vertex_coordinates()
    x = X.copy()
    x[0] += 0.08 * np.sin(2 * np.pi * X[0])                                 # graded along the face (periodic in x)
    top, end = disc.body_origin[1] + size[1], disc.cell.domain_size[1]
    ramp = np.where(X[1] > top - 1e-9, (end - X[1]) / (end - top), 0.0)    # 1 on the top face, 0 one period up
    for bend in (0.0, 0.3):
        x[1] = X[1] + ramp * bend * (x[0] - 0.5) ** 2                       # the top face bent, the frame follows
        disc.grid.set_grid_deformation(x)
        forces = disc.boundary_forces({'top': lambda p: [0.0 * p[0], 1.0 + 2.0 * p[0]]})
        face, _, _ = constraints.face_nodes(disc, 'top')                     # [2, 17]: the periodic node repeated
        segment = np.linalg.norm(np.diff(face, axis=1), axis=0)
        midpoint = 0.5 * (face[:, 1:] + face[:, :-1])
        expected = np.sum((1.0 + 2.0 * midpoint[0]) * segment)               # exact: t linear along each segment
        assert global_sum(disc, forces.s[1]) == pytest.approx(expected, rel=1e-12)
        assert global_sum(disc, forces.s[0]) == pytest.approx(0.0, abs=1e-14)
        if bend == 0.0:
            np.testing.assert_allclose(np.sum(segment), size[0], rtol=1e-12)  # planar: the length of the face


def test_forces_on_a_tilted_face_of_a_3d_adapted_grid():
    """3D: the top face tilted (its nodes moved normal to it, linearly in x) and graded within it: the forces of a
    constant traction sum to t times the area of the tilted face, A sqrt(1 + c^2)."""
    size, nb, c = [0.6, 0.4, 0.5], (6, 4, 5), 0.1
    disc = body_discretization(size, {'bottom': 'clamped', 'top': 'free', 'left': 'free', 'back': 'free'}, nb,
                               grid='adapted', void_thickness=0.2)
    X = disc.grid.regular_vertex_coordinates()
    x = distort_keeping_faces_planar(disc, amplitude=0.2)
    origin = disc.body_origin
    top, end = origin[1] + size[1], disc.cell.domain_size[1]
    ramp = np.where(X[1] > top - 1e-9, (end - X[1]) / (end - top), 0.0)    # 1 on the top face, 0 one period up
    x[1] += ramp * c * (x[0] - origin[0])                                     # the top face tilted
    disc.grid.set_grid_deformation(x)
    forces = disc.boundary_forces({'top': [0.0, -2.0, 0.5]})
    area = size[0] * size[2] * np.sqrt(1 + c ** 2)
    np.testing.assert_allclose([global_sum(disc, forces.s[k]) for k in range(3)], [0.0, -2.0 * area, 0.5 * area],
                               rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize('dim, element', [(2, 'bilinear_rectangle'), (2, 'linear_triangles'),
                                          (3, 'trilinear_hexahedron')])
def test_patch_test_on_an_adapted_grid_with_faces(dim, element):
    """Uniaxial tension of a block (left, bottom (and back) faces sliding, a traction on the right face) on a distorted
    grid whose faces stay planar: the stress is t e_x e_x in every element of the body."""
    size, nb = ([1.0, 0.6], (10, 6)) if dim == 2 else ([1.0, 0.6, 0.4], (5, 3, 2))
    boundaries = {'left': 'sliding', 'bottom': 'sliding'} | ({'back': 'sliding'} if dim == 3 else {})
    disc = body_discretization(size, boundaries, nb, element=element, grid='adapted', void_thickness=0.2)
    disc.grid.set_grid_deformation(distort_keeping_faces_planar(disc))
    assert disc.grid.min_J < 0.9                                              # the grid has moved
    C, t = isotropic(dim), 1e-3
    traction = np.zeros(dim)
    traction[0] = t
    u, its, M = solve(disc, solid_material(disc, C), C, disc.boundary_constraints(),
                      disc.boundary_forces({'right': traction}), tol=1e-11)
    strain = disc.get_gradient_size_field(name='strain')
    disc.apply_gradient_operator_symmetrized_mugrid(u, strain)
    stress = np.einsum('ijkl,klq...->ijq...', C, to_host(strain.s))[..., disc.body_pixel_mask()]
    expected = np.zeros((dim, dim, 1, 1))
    expected[0, 0] = t
    np.testing.assert_allclose(stress, np.broadcast_to(expected, stress.shape), rtol=0, atol=1e-7 * t)


def test_sliding_faces_must_stay_planar_on_an_adapted_grid():
    disc = body_discretization([1.0, 0.5], {'bottom': 'sliding', 'top': 'clamped'}, (8, 4), grid='adapted')
    X = disc.grid.regular_vertex_coordinates()
    disc.grid.set_grid_deformation(distort_keeping_faces_planar(disc))
    disc.boundary_constraints()                                               # moved within the faces: fine
    x = distort_keeping_faces_planar(disc)
    top = disc.body_origin[1] + 0.5
    x[1] += np.where(np.isclose(X[1], top), 0.01 * np.sin(2 * np.pi * X[0]), 0.0)      # the clamped face bent
    disc.grid.set_grid_deformation(x)
    disc.boundary_constraints()                                               # a clamped face may be curved
    x[1] += np.where(np.isclose(X[1], disc.body_origin[1]), 0.01 * np.sin(2 * np.pi * X[0]), 0.0)  # the sliding one
    disc.grid.set_grid_deformation(x)
    with pytest.raises(ValueError, match='sliding face .bottom. is not a plane'):
        disc.boundary_constraints()


# ---------------------------------------------------------------------------
# CPU = GPU, serial = MPI
# ---------------------------------------------------------------------------
CASES = [(2, {'left': 'clamped', 'bottom': 'free'}, 'auto'), (2, {'left': 'clamped', 'bottom': 'clamped'}, 'auto'),
         (2, {'left': 'clamped', 'bottom': 'free'}, 'dense'), (2, {'left': 'clamped', 'bottom': 'free'}, 'cg'),
         (3, {'left': 'clamped', 'bottom': 'free', 'back': 'free'}, 'auto'),
         (3, {'left': 'clamped', 'bottom': 'clamped', 'back': 'free'}, 'auto'),
         (2, {'left': 'clamped', 'bottom': 'free'}, 'adapted'),
         (3, {'left': 'clamped', 'bottom': 'sliding'}, 'adapted')]


def compute_reference_values(device='cpu'):
    """Iterations and compliance of the corrected Green on cantilevers and boxes with a heterogeneous body (a function
    of the global position: the same numbers on any number of ranks); 'adapted': on a distorted grid, with a traction
    that depends on the position."""
    values = {}
    for dim, boundaries, solver in CASES:
        size = [1.0, 0.4, 0.3][:dim]
        grid = 'adapted' if solver == 'adapted' else 'regular'
        disc = body_discretization(size, boundaries, tuple(int(round(L * (40 if dim == 2 else 13))) for L in size),
                                   device=device, grid=grid)
        if grid == 'adapted':
            disc.grid.set_grid_deformation(distort_keeping_faces_planar(disc))
        C = isotropic(dim)
        material = solid_material(disc, C, scale=lambda X: 1.0 + 0.5 * np.sin(2 * np.pi * X[0]))
        if grid == 'adapted':
            def traction(p):
                return [0.0 * p[0], -1e-3 * (1.0 + p[1])] + [0.0 * p[0]] * (dim - 2)
        else:
            traction = np.zeros(dim)
            traction[1] = -1e-3
        forces = disc.boundary_forces({'right': traction})
        u, its, M = solve(disc, material, C, disc.boundary_constraints(), forces,
                          solver='auto' if grid == 'adapted' else solver)
        values[f'{dim}D {sorted(boundaries.items())} {solver}'] = [its, global_sum(disc, forces.s * u.s)]
    return values


@pytest.mark.skipif(not HAS_GPU, reason='no GPU')
def test_cpu_and_gpu_agree():
    cpu, gpu = compute_reference_values('cpu'), compute_reference_values('gpu')
    for name in cpu:
        assert gpu[name][0] == cpu[name][0], name
        assert gpu[name][1] == pytest.approx(cpu[name][1], rel=1e-10), name


@pytest.mark.skipif(MPI.COMM_WORLD.size > 1, reason='driver test: it spawns its own mpirun, run it without mpirun')
def test_serial_and_mpi_give_the_same_results(tmp_path):
    if not any(os.access(os.path.join(path, 'mpirun'), os.X_OK)
               for path in os.environ.get('PATH', '').split(os.pathsep)):
        pytest.skip('mpirun not found')
    import muGrid
    if not muGrid.has_mpi:
        pytest.skip('muGrid built without MPI (e.g. the PyPI wheel)')
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith(('OMPI_', 'PMIX_', 'PMI_'))}
    results = {}
    ranks = (1, 2, 4) if (os.cpu_count() or 1) >= 4 else (1, 2)       # 4 ranks: pencils in 3D
    for nb_ranks in ranks:
        output = tmp_path / f'boundaries_{nb_ranks}.json'
        run = subprocess.run(['mpirun', '-n', str(nb_ranks), sys.executable, '-m', 'mpi4py', __file__, str(output)],
                             env=environment, capture_output=True, text=True)
        assert run.returncode == 0, f'mpirun -n {nb_ranks} failed:\n{run.stdout}\n{run.stderr}'
        results[nb_ranks] = json.loads(output.read_text())
    for nb_ranks in ranks[1:]:
        for name in results[1]:
            assert results[nb_ranks][name][0] == results[1][name][0], (nb_ranks, name)
            assert results[nb_ranks][name][1] == pytest.approx(results[1][name][1], rel=1e-10), (nb_ranks, name)


if __name__ == '__main__':
    # entry point of test_serial_and_mpi_give_the_same_results: mpirun -n <n> python test_boundaries.py <output.json>
    warnings.simplefilter('ignore')
    values = compute_reference_values()
    if MPI.COMM_WORLD.rank == 0:
        with open(sys.argv[1], 'w') as f:
            json.dump(values, f)
