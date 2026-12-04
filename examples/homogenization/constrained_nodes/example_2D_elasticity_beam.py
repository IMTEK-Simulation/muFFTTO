"""
Cantilever beam, a body with faces.

A vertical beam (W x L = 0.25 x 2, plane strain) is a body with faces (domain.Domain): muFFTTO computes on a periodic
cell and surrounds the beam with a void frame (zero stiffness) on every face that is not periodic, so it does not touch
its periodic images. The bottom face is clamped and the top face carries a uniform shear traction of total force F:

    beam = domain.Domain([W, L], 'elasticity', boundaries={'bottom': 'clamped', 'top': 'free', ...}, void_thickness=t)
    bc = disc.boundary_constraints()               # the clamp: P onto the clamped dofs, Q = I - P, the values u_D
    f = disc.boundary_forces({'top': [F / W, 0]})  # consistent nodal forces of the traction

CG solves Q K Q u = Q f - Q K P u_D on the free dofs, preconditioned by the corrected Green operator
(Q K_ref Q)^-1 of the clamped beam material. The macro gradient is zero, so the displacement fluctuation is the total
displacement.

Checks: tip deflection vs. Euler-Bernoulli / Timoshenko (plane strain), reaction force at the clamp = -F.
"""
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))

import numpy as np
import time
from mpi4py import MPI

from muGrid import Solvers

from muFFTTO import domain
from muFFTTO import material_models
from muFFTTO import preconditioners
from muFFTTO import tensor_operations

device = os.environ.get('DEVICE', 'cpu')  # 'cpu' or 'gpu'
if device == 'gpu':
    import cupy as xp
else:
    xp = np

# square pixels of fixed size; the beam has a fixed number of pixels, the void frame is added on all four sides
pixel_size = 1 / 32
nb_beam_pixels = (8, 64)  # beam width x height in pixels
vacuum_thickness = int(os.environ.get('VACUUM', 4))  # number of vacuum pixels on each side
beam_width, beam_length = nb_beam_pixels[0] * pixel_size, nb_beam_pixels[1] * pixel_size

beam = domain.Domain([beam_width, beam_length], 'elasticity', void_thickness=vacuum_thickness * pixel_size,
                     boundaries={'left': 'free', 'right': 'free', 'bottom': 'clamped', 'top': 'free'})
discretization = domain.Discretization(beam, nb_of_pixels_global=nb_beam_pixels, element_type='bilinear_rectangle',
                                       device=device)
start_time = time.time()
print(f'{MPI.COMM_WORLD.rank:6} {MPI.COMM_WORLD.size:6} {str(discretization.fft.nb_domain_grid_pts):>15} '
      f'{str(discretization.fft.nb_subdomain_grid_pts):>15} {str(discretization.fft.subdomain_locations):>15}')

# material: beam with E, poisson (plane strain), vacuum with zero stiffness
E_young, poisson = 1.0, 0.2
lam, mu = material_models.get_lame_parameters(E=E_young, poisson=poisson)
beam_pixels = xp.asarray(discretization.body_pixel_mask())

lam_11qxyz = discretization.get_quad_field_scalar(name='lam_first_lame')
mu_11qxyz = discretization.get_quad_field_scalar(name='mu_second_lame')
lam_11qxyz.s[...] = 0
mu_11qxyz.s[...] = 0
lam_11qxyz.s[..., beam_pixels] = lam
mu_11qxyz.s[..., beam_pixels] = mu

material = material_models.LinearElastic(discretization=discretization,
                                         lam_1qxyz=lam_11qxyz,
                                         mu_1qxyz=mu_11qxyz,
                                         name='linear_isotropic_elasticity')

# the clamp: both displacement components of the bottom face fixed, u_D = 0 (the clamp continues through the void
# frame, where it changes nothing)
bc = discretization.boundary_constraints()

# the force on the top: total force F as a uniform traction F / W, consistent nodal forces
total_force = np.array([1e-4, 0.0])  # (F_x, F_y), per unit thickness; tip deflection ~ 0.1 beam length
force_field = discretization.boundary_forces({'top': total_force / beam_width}, name='force_field')


def K_fun(x, Ax):
    discretization.apply_system_matrix_mugrid_explicit_stress(constitutive=material.get_stress,
                                                              input_field_inxyz=x,
                                                              output_field_inxyz=Ax,
                                                              formulation='small_strain')


# corrected Green preconditioner: the inverse of the clamped problem with the beam material everywhere
elastic_C_ref = material_models.get_elastic_tensor_from_lame(dim=discretization.domain_dimension, lam=lam, mu=mu)
preconditioner = preconditioners.CorrectedGreen(discretization, elastic_C_ref, bc, formulation='small_strain')

rhs_field = discretization.get_unknown_size_field(name='rhs_field')
solution_field = discretization.get_unknown_size_field(name='solution')

nb_iterations = [0]


def callback(iteration, fields):
    nb_iterations[0] = iteration
    if discretization.communicator.rank == 0:
        print(f"{iteration:5} norm of residual = {fields['rr']:.5}")


# K u = f, no macro gradient: the right-hand side is the applied nodal force only
rhs_field.s[...] = force_field.s
# right-hand side with constraints: Q(f) - Q K P(u_D)
bc.apply_to_rhs(rhs_field, K_fun)

Solvers.conjugate_gradients(
    comm=discretization.communicator,
    fc=discretization.field_collection,
    hessp=bc.project_operator(K_fun),  # Q K Q
    b=rhs_field,
    x=solution_field,
    prec=preconditioner.apply,  # (Q K_ref Q)^-1
    rtol=1e-8,
    maxiter=5000,
    callback=callback)

# full displacement u = Q(u) + P(u_D)
bc.impose_prescribed_values(solution_field)

# ----------------------------------------------------------------------
# checks
reduction = discretization.mpi_reduction
u_s = tensor_operations.to_host(solution_field.s)
# tip deflection: mean displacement of the nodes of the top face
top_nodes = discretization.face_node_mask('top')[0]
nb_top_nodes = reduction.sum(np.asarray(np.sum(top_nodes)))
tip_displacement = np.array([reduction.sum(np.asarray(np.sum(u_s[d, 0][top_nodes])))
                             for d in range(2)]) / nb_top_nodes

# reaction force of the clamp: R = P(K u - f), the forces at the clamped dofs (zero elsewhere)
reactions = tensor_operations.to_host(bc.reactions(K_fun, solution_field, force_field).s)
reaction_force = np.array([reduction.sum(np.asarray(np.sum(reactions[d]))) for d in range(2)])
# residual on the free dofs (should be ~0): Q(K u - f)
residual = discretization.get_unknown_size_field(name='residual')
K_fun(solution_field, residual)
residual.s[...] -= force_field.s
bc.apply_free_node_projection(residual)
max_free_residual = float(reduction.max(np.asarray(float(xp.max(xp.abs(residual.s))))))

# Euler-Bernoulli and Timoshenko (shear correction 5/6), plane strain, per unit thickness
E_plane_strain = E_young / (1 - poisson ** 2)
second_moment = beam_width ** 3 / 12
deflection_EB = total_force[0] * beam_length ** 3 / (3 * E_plane_strain * second_moment)
deflection_Timoshenko = deflection_EB + total_force[0] * beam_length / (5 / 6 * mu * beam_width)

if discretization.communicator.rank == 0:
    print(f'CG iterations                 = {nb_iterations[0]}')
    print(f'max free residual |Ku - f|    = {max_free_residual:.3e}')
    print(f'applied force F               = {total_force}')
    print(f'reaction force at the clamp R = {reaction_force}   (R + F = {reaction_force + total_force})')
    print(f'tip displacement (mean, top)  = {tip_displacement}')
    print(f'Euler-Bernoulli deflection    = {deflection_EB:.6e}   '
          f'(FE / EB = {tip_displacement[0] / deflection_EB:.4f})')
    print(f'Timoshenko deflection         = {deflection_Timoshenko:.6e}   '
          f'(FE / Timoshenko = {tip_displacement[0] / deflection_Timoshenko:.4f})')

if discretization.communicator.size == 1:
    import matplotlib.pyplot as plt

    from muFFTTO import visualization_utils

    # bending stress sigma_yy, pixel average of the quadrature points
    strain_field = discretization.get_gradient_size_field(name='strain_field')
    stress_field = discretization.get_gradient_size_field(name='stress_field')
    discretization.apply_gradient_operator_symmetrized_mugrid(u_inxyz=solution_field, grad_u_ijqxyz=strain_field)
    material.get_stress(strain_field, stress_field)
    sigma_yy = tensor_operations.to_host(stress_field.s[1, 1]).mean(axis=0)

    # the deformed beam at true scale (linear elasticity: scale the force to change the picture)
    x_deformed = visualization_utils.get_deformed_grid_coords_two_dim(discretization, np.zeros((2, 2)),
                                                                      solution_field, physical_coordinates=True)
    body_pixels = discretization.body_pixel_mask()
    fig, ax = plt.subplots(figsize=(3.5, 7))
    mesh = ax.pcolormesh(x_deformed[0], x_deformed[1], np.ma.masked_where(~body_pixels, sigma_yy), cmap='coolwarm',
                         shading='flat')
    x0, y0 = discretization.body_origin
    ax.plot([x0, x0 + beam_width], [y0, y0], color='#eb6834', lw=3)                       # the clamp
    ax.set_aspect('equal')
    ax.set_title(r'cantilever, $\sigma_{yy}$ (true scale)')
    fig.colorbar(mesh, ax=ax)
    fig.tight_layout()
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures',
                          os.path.splitext(os.path.basename(__file__))[0])
    os.makedirs(folder, exist_ok=True)
    fig.savefig(os.path.join(folder, 'beam.png'), dpi=150)
    print(f'figure: {os.path.join(folder, "beam.png")}')

print("Elapsed time: ", time.time() - start_time)
