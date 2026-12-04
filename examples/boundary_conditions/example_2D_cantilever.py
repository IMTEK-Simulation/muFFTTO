"""
A cantilever: a body with clamped and free faces.

The beam (L x H = 1 x 0.125, plane strain) is clamped at its left face and loaded by a uniform shear traction on its
right face; the other faces are free. muFFTTO computes on a periodic cell, so the discretization surrounds the body
with a void frame (zero stiffness) of a fixed physical thickness on every face that is not periodic:

    body = domain.Domain([L, H], 'elasticity', boundaries={'left': 'clamped', 'bottom': 'free'}, void_thickness=t)
    disc = domain.Discretization(body, nb_of_pixels_global=(n_L, n_H))      # n_L x n_H: the pixels of the body

(a face that is not given is periodic, or free if the opposite face is given: here right and top are free).

The clamp prescribes the displacement of the nodes of the left face. CG solves on the free dofs,

    Q K Q u = Q f - Q K P(u_D),     P: projection onto the prescribed dofs, Q = I - P,

with ``bc = disc.boundary_constraints()`` (P, Q and the prescribed values u_D; the clamp continues through the void
frame, where it changes nothing) and ``f = disc.boundary_forces({'right': t})`` (the nodal forces of the traction).

Two preconditioners:

* projected Green   Q G Q: the Green operator of the reference material with the clamped dofs projected out. It does
                    not know the clamp: its largest eigenvalue grows like 1/h, and so does the number of iterations.
* corrected Green   (Q K_ref Q)^-1, the inverse of the clamped reference problem: two Green applications and a small
                    solve on the clamped dofs, by an FFT along the clamped line. Its eigenvalues are at most 1, and
                    the number of iterations stays the same on every grid.

The script refines the grid, prints the iterations of both and the tip deflection against Timoshenko's beam theory,
and draws the deformed beam of the finest grid.

Run:  python example_2D_cantilever.py      (also with mpirun; DEVICE=gpu for the GPU)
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

L, H = 1.0, 0.125                          # the beam
void_thickness = 0.0625                    # the frame around it, in physical units
E_young, poisson = 1.0, 0.2
shear_traction = -1e-4                     # on the right face (force per area): tip load P = shear_traction * H

lam, mu = material_models.get_lame_parameters(E=E_young, poisson=poisson)
C = material_models.get_elastic_tensor_from_lame(dim=2, lam=lam, mu=mu)
body = domain.Domain([L, H], 'elasticity', boundaries={'left': 'clamped', 'bottom': 'free'},
                     void_thickness=void_thickness)

for n_H in (8, 16, 32, 64):
    disc = domain.Discretization(body, nb_of_pixels_global=(int(L / H) * n_H, n_H), element_type='bilinear_rectangle',
                                 device=device)
    rank = disc.communicator.rank

    # material: C on the body, zero in the void frame (s = 1 / 0)
    s = disc.get_quad_field_scalar(name='solid')
    s.s[...] = 0.0
    s.s[..., xp.asarray(disc.body_pixel_mask())] = 1.0
    material = ScaledMaterial([(s, C)])

    bc = disc.boundary_constraints()                                    # the clamp: u = 0 on the left face
    forces = disc.boundary_forces({'right': [0.0, shear_traction]})     # the traction on the right face

    def K(x, Kx):
        disc.apply_system_matrix_mugrid(material, x, Kx, formulation='small_strain')

    results = {}
    for name in ('projected Green', 'corrected Green'):
        if name == 'projected Green':
            M = bc.project_preconditioner(preconditioners.Green(disc, C, formulation='small_strain').apply)
        else:
            M = preconditioners.CorrectedGreen(disc, C, bc, formulation='small_strain').apply
        rhs, u = disc.get_unknown_size_field(name='rhs'), disc.get_unknown_size_field(name='u')
        rhs.s[...] = forces.s
        bc.apply_to_rhs(rhs, K)                                         # Q f - Q K P(u_D)
        u.s[...] = 0.0
        _, info = solvers.conjugate_gradients(disc.communicator, disc.field_collection, bc.project_operator(K),
                                              rhs, u, M, tol=1e-6, maxiter=5000)
        bc.impose_prescribed_values(u)                                  # u = Q u + P u_D
        results[name] = info['iterations']

    # tip deflection: the mean vertical displacement of the right face
    right = disc.face_node_mask('right')[0]
    tip = (disc.mpi_reduction.sum(np.asarray(float(np.sum(to_host(u.s[1, 0])[right]))))
           / disc.mpi_reduction.sum(np.asarray(float(right.sum()))))
    P = shear_traction * H
    E_plane_strain = E_young / (1 - poisson ** 2)
    timoshenko = P * L ** 3 / (3 * E_plane_strain * H ** 3 / 12) + P * L / (5 / 6 * mu * H)
    if rank == 0:
        print(f'n_H = {n_H:3} (grid {disc.nb_of_pixels_global}): CG iterations projected Green '
              f'{results["projected Green"]:3}, corrected Green {results["corrected Green"]:3}; '
              f'tip deflection / Timoshenko {tip / timoshenko:.4f}')

# figure: the deformed beam of the finest grid, coloured by sigma_xx (serial only: the plot needs the whole grid)
if disc.communicator.size == 1:
    import matplotlib.pyplot as plt

    from muFFTTO import visualization_utils

    strain, stress = disc.get_gradient_size_field(name='strain'), disc.get_gradient_size_field(name='stress')
    disc.apply_gradient_operator_symmetrized_mugrid(u, strain)
    stress.s[...] = xp.einsum('ijkl,klq...->ijq...', xp.asarray(C), strain.s) * s.s[0]
    sigma_xx = to_host(stress.s[0, 0]).mean(axis=0)
    x = visualization_utils.get_grid_coords_two_dim(disc, physical_coordinates=True)
    x_deformed = visualization_utils.get_deformed_grid_coords_two_dim(disc, np.zeros((2, 2)), u,
                                                                      physical_coordinates=True)
    scale = 0.1 * L / np.abs(to_host(u.s)).max()
    x_plot = x + scale * (x_deformed - x)
    body_pixels = disc.body_pixel_mask()
    fig, ax = plt.subplots(figsize=(10, 3))
    mesh = ax.pcolormesh(x_plot[0], x_plot[1], np.ma.masked_where(~body_pixels, sigma_xx), cmap='coolwarm',
                         shading='flat')
    ax.set_aspect('equal')
    ax.set_title(f'cantilever, displacement x{scale:.3g}, bending stress $\\sigma_{{xx}}$')
    fig.colorbar(mesh, ax=ax)
    fig.tight_layout()
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures',
                          os.path.splitext(os.path.basename(__file__))[0])
    os.makedirs(folder, exist_ok=True)
    fig.savefig(os.path.join(folder, 'cantilever.png'), dpi=150)
    print(f'figure: {os.path.join(folder, "cantilever.png")}')
