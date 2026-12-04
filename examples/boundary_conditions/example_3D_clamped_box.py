"""
A box clamped on all six faces: clamped planes in three directions.

A unit cube with a spherical hole (radius 0.3) in the middle, clamped on all its faces and loaded by its own weight
(a uniform body force in -y on the solid). As in example_2D_cantilever.py the discretization surrounds the body with
a void frame, ``disc.boundary_constraints()`` clamps the faces and CG solves on the free dofs.

The corrected Green preconditioner (Q K_ref Q)^-1 solves, in every application, a small system with the capacitance
matrix S = P G P of the clamped dofs. Each clamp runs through the void frame over the whole periodic cell (zero
stiffness there: the same problem), so the clamped dofs are six full grid planes, two per direction. The planes of
one direction alone would be inverted exactly by an FFT over the planes; planes of several directions cross at the
edges of the box, so ``CorrectedGreen`` solves with S by an inner PCG, each direction inverted by its FFT. The
outer number of iterations stays the same under refinement; the inner one grows slowly.

The script refines the grid and prints the outer CG iterations of the projected and the corrected Green, the inner
iterations and the compliance (the same for both).

Run:  python example_3D_clamped_box.py      (also with mpirun; DEVICE=gpu for the GPU)
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import numpy as np  # noqa: E402

from muFFTTO import domain, material_models, preconditioners, solvers  # noqa: E402
from muFFTTO.material_data import ScaledMaterial  # noqa: E402
from muFFTTO.tensor_operations import to_host  # noqa: E402

device = os.environ.get('DEVICE', 'cpu')
xp = np
if device == 'gpu':
    import cupy as xp

lam, mu = material_models.get_lame_parameters(E=1.0, poisson=0.3)
C = material_models.get_elastic_tensor_from_lame(dim=3, lam=lam, mu=mu)
body = domain.Domain([1.0, 1.0, 1.0], 'elasticity',
                     boundaries={face: 'clamped' for face in domain.Domain.faces(3)}, void_thickness=0.125)

for n in (8, 16, 32):
    disc = domain.Discretization(body, nb_of_pixels_global=(n, n, n), element_type='trilinear_hexahedron',
                                 device=device)
    # the solid: the body without the hole; X the position of the pixel centres relative to the body
    X = ((np.asarray(disc.fft.icoords) + 0.5) * disc.pixel_size[:, None, None, None]
         - disc.body_origin[:, None, None, None])
    solid = disc.body_pixel_mask() & (np.sum((X - 0.5) ** 2, axis=0) > 0.3 ** 2)
    s = disc.get_quad_field_scalar(name='solid')
    s.s[...] = 0.0
    s.s[..., xp.asarray(solid)] = 1.0
    material = ScaledMaterial([(s, C)])

    bc = disc.boundary_constraints()
    weight = disc.get_unknown_size_field(name='weight')                 # lumped body force, one node per voxel
    weight.s[...] = 0.0
    weight.s[1, 0] = xp.asarray(-1e-3 * np.prod(disc.pixel_size) * solid)

    def K(x, Kx):
        disc.apply_system_matrix_mugrid(material, x, Kx, formulation='small_strain')

    results = {}
    for name in ('projected', 'corrected'):
        if name == 'projected':
            M = bc.project_preconditioner(preconditioners.Green(disc, C, formulation='small_strain').apply)
        else:
            corrected = preconditioners.CorrectedGreen(disc, C, bc, formulation='small_strain')
            M = corrected.apply
        rhs, u = disc.get_unknown_size_field(name='rhs'), disc.get_unknown_size_field(name='u')
        rhs.s[...] = weight.s
        bc.apply_to_rhs(rhs, K)
        u.s[...] = 0.0
        _, info = solvers.conjugate_gradients(disc.communicator, disc.field_collection, bc.project_operator(K),
                                              rhs, u, M, tol=1e-6, maxiter=5000)
        compliance = disc.mpi_reduction.sum(np.asarray(float(np.sum(to_host(weight.s * u.s)))))
        results[name] = (info['iterations'], compliance)
    if disc.communicator.rank == 0:
        print(f'n = {n:3} (grid {disc.nb_of_pixels_global}, {corrected.nb_fixed} clamped dofs, solve of S: '
              f'{corrected.solver}): CG iterations projected Green {results["projected"][0]:3}, corrected Green '
              f'{results["corrected"][0]:3} (inner {np.mean(corrected.inner_iterations):.1f} per application); '
              f'compliance {results["projected"][1]:.6e} / {results["corrected"][1]:.6e}')
