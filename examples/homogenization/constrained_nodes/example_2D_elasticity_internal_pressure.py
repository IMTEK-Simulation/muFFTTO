"""
A plate with a pressurized square hole, a free body.

The plate (1 x 1, plane strain, E = 1, nu = 0.2) is a body with faces (domain.Domain) whose four faces are free:
muFFTTO computes on a periodic cell and surrounds the plate with a void frame (zero stiffness), so it does not touch its
periodic images. The square hole in its centre (0.5 x 0.5) is filled with a fluid of pressure p.

The fluid acts on the plate as the stress sigma = -p I in the hole: the right-hand side of that stress,
-B^T W sigma = int_hole B^T p I = int_(boundary of the hole) N p n, gives the consistent nodal forces on the boundary
of the hole (no need to find boundary nodes or normals).

No face is clamped: the pressure has no net force and no moment, so the problem is solvable, and CG with the Green
preconditioner finds the displacement up to a rigid-body motion.

Check, the average-stress theorem for a free body: int_plate sigma dx = p |hole| I, so the mean stress over the plate is
p |hole| / |plate| I = 0.025 I.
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

plate_size = 1.0
N = 256                       # pixels of the plate per direction
void_pressure = 0.1           # p

plate = domain.Domain([plate_size, plate_size], 'elasticity', void_thickness=plate_size / 64,
                      boundaries={'left': 'free', 'right': 'free', 'bottom': 'free', 'top': 'free'})
discretization = domain.Discretization(plate, nb_of_pixels_global=(N, N), element_type='bilinear_rectangle',
                                       device=device)
dim = discretization.domain_dimension
start_time = time.time()
print(f'{MPI.COMM_WORLD.rank:6} {MPI.COMM_WORLD.size:6} {str(discretization.fft.nb_domain_grid_pts):>15} '
      f'{str(discretization.fft.nb_subdomain_grid_pts):>15} {str(discretization.fft.subdomain_locations):>15}')

# the hole: pixels of the plate (by their GLOBAL index in the plate, MPI-safe) in its central square
ix, iy = (np.asarray(i) - offset for i, offset in zip(discretization.fft.icoords, discretization.body_pixel_offset))
hole_host = (ix >= N // 4) & (ix < 3 * N // 4) & (iy >= N // 4) & (iy < 3 * N // 4)
solid_host = discretization.body_pixel_mask() & ~hole_host
hole, solid = xp.asarray(hole_host), xp.asarray(solid_host)

# material: the plate, zero stiffness in the hole and in the void frame
lam, mu = material_models.get_lame_parameters(E=1, poisson=0.2)
lam_11qxyz = discretization.get_quad_field_scalar(name='lam_first_lame')
mu_11qxyz = discretization.get_quad_field_scalar(name='mu_second_lame')
lam_11qxyz.s[...] = 0
mu_11qxyz.s[...] = 0
lam_11qxyz.s[..., solid] = lam
mu_11qxyz.s[..., solid] = mu

material = material_models.LinearElastic(discretization=discretization,
                                         lam_1qxyz=lam_11qxyz,
                                         mu_1qxyz=mu_11qxyz,
                                         name='linear_isotropic_elasticity')


def K_fun(x, Ax):
    discretization.apply_system_matrix_mugrid_explicit_stress(constitutive=material.get_stress,
                                                              input_field_inxyz=x,
                                                              output_field_inxyz=Ax,
                                                              formulation='small_strain')


# Green preconditioner: the inverse of the stiffness of the plate material, block-diagonal in Fourier space
elastic_C_ref = material_models.get_elastic_tensor_from_lame(dim=dim, lam=lam, mu=mu)
preconditioner = preconditioners.Green(discretization, elastic_C_ref)


# the forces of the fluid: the right-hand side of the stress -p I in the hole
def fluid_stress(gradient_ijqxyz, stress_ijqxyz):
    stress_ijqxyz.s[...] = 0
    for d in range(dim):
        stress_ijqxyz.s[d, d][:, hole] = -void_pressure


zero_gradient = discretization.get_gradient_size_field(name='zero_gradient')
zero_gradient.s[...] = 0
rhs_field = discretization.get_unknown_size_field(name='rhs_field')
discretization.get_rhs_explicit_stress_mugrid(stress_function=fluid_stress, gradient_field_ijqxyz=zero_gradient,
                                              rhs_inxyz=rhs_field)
solution_field = discretization.get_unknown_size_field(name='solution')


def callback(iteration, fields):
    if discretization.communicator.rank == 0:
        print(f"{iteration:5} norm of residual = {fields['rr']:.5}")


Solvers.conjugate_gradients(
    comm=discretization.communicator,
    fc=discretization.field_collection,
    hessp=K_fun,
    b=rhs_field,
    x=solution_field,
    prec=preconditioner.apply,
    rtol=1e-6,
    maxiter=2000,
    callback=callback)

# ----------------------------------------------------------------------
# the average-stress theorem: int_plate sigma dx = p |hole| I (the stress of the solid, without the fluid)
cell_average_stress = discretization.get_homogenized_stress_mugrid_explicit_stress(
    constitutive=material.get_stress,
    displacement_field_inxyz=solution_field,
    macro_gradient_field_ijqxyz=zero_gradient,
    formulation='small_strain')
cell_area = float(np.prod(discretization.cell.domain_size))
hole_area = (plate_size / 2) ** 2
plate_average_stress = np.asarray(cell_average_stress) * cell_area / plate_size ** 2

if MPI.COMM_WORLD.rank == 0:
    print('mean stress over the plate =\n' +
          np.array2string(plate_average_stress, formatter={'float_kind': lambda x: f"{x:0.8f}"}))
    print(f'p |hole| / |plate| = {void_pressure * hole_area / plate_size ** 2:.8f}')

if discretization.communicator.size == 1:
    import matplotlib.pyplot as plt

    from muFFTTO import visualization_utils

    # the deformed plate, displacement x scale, coloured by the mean stress (sigma_xx + sigma_yy) / 2
    strain_field = discretization.get_gradient_size_field(name='strain_field')
    stress_field = discretization.get_gradient_size_field(name='stress_field')
    discretization.apply_gradient_operator_symmetrized_mugrid(u_inxyz=solution_field, grad_u_ijqxyz=strain_field)
    material.get_stress(strain_field, stress_field)
    mean_stress = tensor_operations.to_host(stress_field.s[0, 0] + stress_field.s[1, 1]).mean(axis=0) / 2
    x = visualization_utils.get_grid_coords_two_dim(discretization, physical_coordinates=True)
    x_deformed = visualization_utils.get_deformed_grid_coords_two_dim(discretization, np.zeros((2, 2)),
                                                                      solution_field, physical_coordinates=True)
    scale = 0.05 * plate_size / np.abs(tensor_operations.to_host(solution_field.s)[:, 0][:, solid_host]).max()
    x_plot = x + scale * (x_deformed - x)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    limit = np.percentile(np.abs(mean_stress[solid_host]), 99)       # the corners of the hole are singular
    mesh = ax.pcolormesh(x_plot[0], x_plot[1], np.ma.masked_where(~solid_host, mean_stress), cmap='coolwarm',
                         shading='flat', vmin=-limit, vmax=limit)
    ax.set_aspect('equal')
    ax.set_title(f'pressurized hole, displacement x{scale:.3g}, $(\\sigma_{{xx}} + \\sigma_{{yy}}) / 2$')
    fig.colorbar(mesh, ax=ax)
    fig.tight_layout()
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures',
                          os.path.splitext(os.path.basename(__file__))[0])
    os.makedirs(folder, exist_ok=True)
    fig.savefig(os.path.join(folder, 'internal_pressure.png'), dpi=150)
    print(f'figure: {os.path.join(folder, "internal_pressure.png")}')

print("Elapsed time: ", time.time() - start_time)
