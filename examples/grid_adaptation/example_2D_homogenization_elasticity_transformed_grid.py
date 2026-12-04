"""
Homogenized elastic tangent of a square inclusion on a grid deformed by an analytic map.

The grid is the regular grid of 32 x 32 pixels with its vertices moved by

    x = X + d(X),    d_x = 0.01 sin(2 pi X) sin(2 pi Y),    d_y = 0,

and every pixel keeps its material (inclusion 100 times stiffer than the matrix). The discretization is created with
``grid='adapted'``; ``grid.set_grid_deformation(x)`` moves its vertices and computes ``F^-1`` and ``J = det F`` at
the quadrature points. Everything else is the same code as on the regular grid: the system matrix, the right-hand
side and the homogenized stress act on the physical grid (``grad_x = grad_X . F^-1``, ``dx = J dX``, see
:mod:`muFFTTO.grids`), and the Green preconditioner is that of the regular grid.

Run:  python example_2D_homogenization_elasticity_transformed_grid.py      (figure in figures/<script name>/)
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import numpy as np  # noqa: E402

from muFFTTO import domain, grid_adaptation, material_models, microstructure_library, preconditioners  # noqa: E402
from muFFTTO import solvers  # noqa: E402

nb_pixels = (32, 32)
formulation = 'small_strain'
contrast = 1e2                                           # stiffness of the inclusion / stiffness of the matrix

cell = domain.PeriodicUnitCell(domain_size=[1.0, 1.0], problem_type='elasticity')
discretization = domain.Discretization(cell, nb_of_pixels_global=nb_pixels, element_type='linear_triangles',
                                       grid='adapted')
rank = discretization.communicator.rank

# 1. the grid: move the vertices with the analytic map
X = discretization.grid.regular_vertex_coordinates()     # [2, nx, ny]: the vertices of the local pixels
x = X.copy()
x[0] += 0.01 * np.sin(2 * np.pi * X[0]) * np.sin(2 * np.pi * X[1])
discretization.grid.set_grid_deformation(x)
if rank == 0:
    print(f'J = det F between {discretization.grid.min_J:.4f} and {discretization.grid.max_J:.4f}')

# 2. material: one stiffness per pixel, the phase of the pixel on the regular grid
phase = microstructure_library.get_geometry(nb_voxels=discretization.nb_of_pixels,
                                            microstructure_name='square_inclusion',
                                            coordinates=discretization.fft.coords)   # 1: matrix, 0: inclusion
K_0, G_0 = material_models.get_bulk_and_shear_modulus(E=1, poisson=0.2)
C_1 = material_models.get_elastic_material_tensor(dim=2, K=K_0, mu=G_0, kind='linear')
C = discretization.get_material_data_size_field_mugrid(name='elastic_tensor')
C.s[...] = C_1[..., np.newaxis, np.newaxis, np.newaxis] * np.where(phase > 0, 1.0, contrast)


# 3. the cell problems for the unit macroscopic strains: K u = -B^T W C E, then <sigma>
def K_fun(u, Ku):
    discretization.apply_system_matrix_mugrid(C, u, Ku, formulation=formulation)


M = preconditioners.Green(discretization, C_1, formulation=formulation)
E_field = discretization.get_gradient_size_field(name='macro_gradient_field')
rhs = discretization.get_unknown_size_field(name='rhs_field')
u = discretization.get_unknown_size_field(name='displacement_fluctuation')
C_eff = np.zeros((2, 2, 2, 2))
for i in range(2):
    for j in range(2):
        E = np.zeros((2, 2))
        E[i, j] = 1.0
        discretization.get_macro_gradient_field_mugrid(E, E_field)
        discretization.get_rhs_mugrid(C, E_field, rhs)
        u.s[...] = 0.0
        _, info = solvers.conjugate_gradients(discretization.communicator, discretization.field_collection, K_fun,
                                              rhs, u, M.apply, tol=1e-10)
        C_eff[:, :, i, j] = discretization.get_homogenized_stress_mugrid(C, u, E_field, formulation=formulation)
        if rank == 0:
            print(f'E_{i}{j} = 1: {info["iterations"]} CG iterations')

if rank == 0:
    print('Homogenized elastic tangent (Voigt) =\n'
          + np.array2string(material_models.compute_Voigt_notation_4order(C_eff),
                            formatter={'float_kind': lambda value: f'{value:0.8f}'}))

# figure: the material on the deformed grid and J at the first quadrature point (the whole grid, gathered on rank 0)
d_grid = grid_adaptation.gather(discretization, x - X)
material = grid_adaptation.gather(discretization, np.where(phase > 0, 0, 1))
J = grid_adaptation.gather(discretization, discretization.grid.J.s[0])
if rank == 0:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    grid_adaptation.plot_grid(axes[0], d_grid, material)
    axes[0].set_title('material on the grid (inclusion dark)')
    x_all = np.indices(d_grid.shape[1:]) / np.reshape(d_grid.shape[1:], (2, 1, 1)) + d_grid     # the unit cell
    corners = np.pad(x_all, ((0, 0), (0, 1), (0, 1)), mode='wrap')    # periodic copies of the first row / column
    corners[0, -1, :] += 1.0
    corners[1, :, -1] += 1.0
    mesh = axes[1].pcolormesh(corners[0], corners[1], J, shading='flat')
    axes[1].set_aspect('equal')
    axes[1].set_title('J = det F (quadrature point 0)')
    fig.colorbar(mesh, ax=axes[1])
    fig.tight_layout()
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures',
                          os.path.splitext(os.path.basename(__file__))[0])
    os.makedirs(folder, exist_ok=True)
    fig.savefig(os.path.join(folder, 'grid.png'), dpi=150)
    print(f'figure: {os.path.join(folder, "grid.png")}')
