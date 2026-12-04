"""
Homogenization of a stiff circular inclusion on a regular and on an adapted grid.

The same problem on grids of 32 x 32 pixels:

* regular grid: every pixel is matrix or inclusion, so the circle becomes a staircase;
* adapted grid: the nodes on the interface move onto the circle, every pixel keeps one material, and the element
  edges follow the circle.

The adaptation is separate from the discretization. The discretization is created with ``grid='adapted'``: its grid
can be moved (it starts regular). An adaptation method of :mod:`muFFTTO.grid_adaptation` computes where the vertices
go, and ``grid.set_grid_deformation(x)`` moves them (it computes ``F^-1`` and ``J`` of the new grid). Here the same
discretization is adapted twice, with the method of Zecevic et al. and with snapping.

On every grid the unknowns, the FFT and the preconditioner live on the regular grid. On the adapted grid the system
matrix ``K`` pulls the operators of the physical grid back to it (``grad_x = grad_X . F^-1``, ``dx = J dX``, see
:mod:`muFFTTO.grids`); the script calls the same functions on every grid. A fine regular grid is the reference.

Run:  python example_2D_adapted_grid_elasticity.py      (also with mpirun; figure in figures/<script name>/)
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import numpy as np  # noqa: E402

from muFFTTO import domain, geometry, grid_adaptation, material_models, preconditioners, solvers  # noqa: E402

nb_pixels = (32, 32)
E_matrix, E_inclusion, poisson = 1.0, 10.0, 0.3       # Young's moduli of the two phases
formulation = 'small_strain'


def effective_stiffness(discretization, phase):
    """Effective stiffness C_eff[i, j, k, l] of a material with one phase per pixel (1: matrix, 0: inclusion), and
    the CG iterations for every unit macroscopic strain."""
    dim = discretization.domain_dimension

    # material: one stiffness tensor per pixel (the same at all its quadrature points)
    C = discretization.get_material_data_size_field_mugrid(name='C')
    for phase_value, E in ((1, E_matrix), (0, E_inclusion)):
        K, G = material_models.get_bulk_and_shear_modulus(E=E, poisson=poisson)
        C_phase = material_models.get_elastic_material_tensor(dim=dim, K=K, mu=G, kind='linear')
        C.s[..., phase == phase_value] = C_phase[..., np.newaxis, np.newaxis]

    def K_fun(u, Ku):                                  # K u: the same call on the regular and the adapted grid
        discretization.apply_system_matrix_mugrid(material_data_field=C, input_field_inxyz=u, output_field_inxyz=Ku,
                                                  formulation=formulation)

    # Green-Jacobi: the Green operator of the regular grid, the diagonal of the physical K
    M = preconditioners.GreenJacobi(discretization, preconditioners.isotropic_identity(dim), C,
                                    formulation=formulation)

    E_field = discretization.get_gradient_size_field(name='E')
    rhs = discretization.get_unknown_size_field(name='rhs')
    u = discretization.get_unknown_size_field(name='u')
    C_eff = np.zeros(4 * (dim,))
    iterations = []
    for k, l in ((0, 0), (1, 1), (0, 1)):
        E = np.zeros((dim, dim))
        E[k, l] = E[l, k] = 1.0                        # unit macroscopic strain (symmetric)
        discretization.get_macro_gradient_field_mugrid(E, E_field)
        discretization.get_rhs_mugrid(C, E_field, rhs)                     # f = -B^T W C E
        u.s[...] = 0.0
        _, info = solvers.conjugate_gradients(discretization.communicator, discretization.field_collection,
                                              K_fun, rhs, u, M, tol=1e-8)
        iterations.append(info['iterations'])
        stress = discretization.get_homogenized_stress_mugrid(C, u, E_field, formulation=formulation)
        C_eff[:, :, k, l] = C_eff[:, :, l, k] = stress
    return C_eff, iterations


def inclusion_area(discretization, phase):
    """Physical area of the inclusion pixels: the integral of their indicator (weights w_q J on the adapted grid)."""
    indicator = discretization.get_quad_field_scalar(name='inclusion_indicator')
    indicator.s[...] = (phase == 0)[np.newaxis, np.newaxis, np.newaxis]
    return discretization.integrate_over_cell_mugrid(indicator)[0, 0]


def pixel_centre_phase(discretization):
    """Phase at the pixel centres of the regular grid (1: matrix, 0: inclusion)."""
    centres = np.asarray(discretization.fft.coords) + 0.5 / np.reshape(discretization.nb_of_pixels_global, (2, 1, 1))
    return geometry.get('circle_inclusion', centres)


def report(name, discretization, phase):
    """Effective stiffness and inclusion area on one grid, printed on rank 0."""
    C_eff, iterations = effective_stiffness(discretization, phase)
    area = inclusion_area(discretization, phase)       # a global sum: called on every MPI rank
    if discretization.communicator.rank == 0:
        print(f'{name:14s} inclusion area {area:.5f} (circle {np.pi * 0.2 ** 2:.5f})   '
              f'C_1111 = {C_eff[0, 0, 0, 0]:.5f}  C_1122 = {C_eff[0, 0, 1, 1]:.5f}  C_1212 = {C_eff[0, 1, 0, 1]:.5f}'
              f'   CG iterations {iterations}')
    return C_eff


cell = domain.PeriodicUnitCell(domain_size=[1.0, 1.0], problem_type='elasticity')
results = {}

# 1. regular grid
regular = domain.Discretization(cell, nb_of_pixels_global=nb_pixels, element_type='bilinear_rectangle')
rank = regular.communicator.rank
phase_regular = pixel_centre_phase(regular)
results['regular 32^2'] = report('regular 32^2', regular, phase_regular)

# 2. adapted grid: the discretization only knows that its grid can move (it starts as the regular grid) ...
adapted = domain.Discretization(cell, nb_of_pixels_global=nb_pixels, element_type='bilinear_rectangle',
                                grid='adapted')
plotted_grids = {}
for method in (grid_adaptation.zecevic, grid_adaptation.snap):
    # ... an adaptation method computes where the vertices go (and the phase of every pixel) ...
    x_adapted, phase = method(adapted, geometry='circle_inclusion')
    # ... and the grid moves there: F^-1 and J of the new grid, used by every operator from now on
    adapted.grid.set_grid_deformation(x_adapted, phase=phase)
    phase_adapted = adapted.grid.phase                  # the phase of the local pixels
    name = f'{method.__name__} 32^2'
    if rank == 0:
        print(f'{name}: J = det F between {adapted.grid.min_J:.3f} and {adapted.grid.max_J:.3f}')
    results[name] = report(name, adapted, phase_adapted)
    plotted_grids[name] = (grid_adaptation.gather(adapted, x_adapted - adapted.grid.regular_vertex_coordinates()),
                           grid_adaptation.gather(adapted, phase))                # the whole grid on rank 0
phase_regular = grid_adaptation.gather(regular, phase_regular)

# 3. reference: a fine regular grid
fine = domain.Discretization(cell, nb_of_pixels_global=(256, 256), element_type='bilinear_rectangle')
results['regular 256^2'] = report('regular 256^2', fine, pixel_centre_phase(fine))

if rank == 0:
    reference = results['regular 256^2']
    for name in ('regular 32^2', 'zecevic 32^2', 'snap 32^2'):
        error = np.max(np.abs(results[name] - reference)) / np.max(np.abs(reference))
        print(f'{name}: relative difference to the 256^2 reference {error:.2e}')

# figure: the grids, coloured by phase
if rank == 0:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    grid_adaptation.plot_grid(axes[0], np.zeros((2, *nb_pixels)), phase_regular)
    for ax, (d_grid, phase) in zip(axes[1:], plotted_grids.values()):
        grid_adaptation.plot_grid(ax, d_grid, phase)
    angle = np.linspace(0, 2 * np.pi, 400)
    for ax, title in zip(axes, ['regular grid'] + [f'adapted grid: {name}' for name in plotted_grids]):
        ax.plot(0.5 + 0.2 * np.cos(angle), 0.5 + 0.2 * np.sin(angle), 'r', linewidth=1.0)
        ax.set_xlim(0.2, 0.8)
        ax.set_ylim(0.2, 0.8)
        ax.set_title(title)
        ax.set_xlabel('x')
        ax.set_ylabel('y')
    fig.tight_layout()
    script_name = os.path.splitext(os.path.basename(__file__))[0]
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures', script_name)
    os.makedirs(folder, exist_ok=True)
    fig.savefig(os.path.join(folder, 'grids.png'), dpi=150)
    print(f'figure: {os.path.join(folder, "grids.png")}')
