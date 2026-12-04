"""
Convergence of the effective bulk modulus on regular and on interface-fitted grids: Hashin's coated cylinder.

A soft core (radius r_1) in a stiff shell (radius r_2), embedded in a matrix whose bulk modulus is Hashin's

    kappa_3 = kappa_2 + phi (kappa_1 - kappa_2) / (1 + (1 - phi) (kappa_1 - kappa_2) / (kappa_2 + mu_2)),
    phi = (r_1 / r_2)^2      (2D, plane strain, kappa = lambda + mu),

is *neutral*: under a hydrostatic strain it does not disturb the uniform field of the matrix. The periodic cell with
one coated cylinder therefore has the effective bulk modulus kappa_3 exactly (whatever the shear modulus of the
matrix), and the error of the computed kappa_eff measures how well a grid represents the two circles:

* regular grid: every pixel takes the material at its centre, the circles become staircases;
* fitted grids (``grid_adaptation.zecevic``, ``grid_adaptation.snap``): the nodes move onto both circles, every pixel
  keeps one material, the element edges follow the circles (as chords).

What is solved, on every grid: the cell problem for the macroscopic strain E = I (hydrostatic, small strain), with
one stiffness tensor per pixel; then sigma_mean = 2 kappa_eff I, so kappa_eff = (sigma_xx + sigma_yy) / 4 of the cell
average. On the fitted grids the operators are pulled back to the regular grid (``grid='adapted'``), the script calls
the same functions on every grid.

The fitted grids are cached in data/ (``cache=``): a second run reads them instead of computing them.

Run:  python example_2D_adapted_grid_hashin.py      (also with mpirun; figure in figures/<script name>/)
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import numpy as np  # noqa: E402

from muFFTTO import domain, grid_adaptation, material_models, preconditioners, solvers  # noqa: E402

grid_sizes = (16, 32, 64, 128, 256)
r_1, r_2 = 0.2, 0.4                                   # core and shell radius, centred in the unit cell
formulation = 'small_strain'
folder = os.path.dirname(os.path.abspath(__file__))
cache = os.path.join(folder, 'data', 'hashin_grids')

# materials (Lame parameters): soft core, stiff shell, matrix with Hashin's bulk modulus (its shear modulus is free)
lam_1, mu_1 = 0.001, 0.005
lam_2, mu_2 = 1.0, 0.5
kappa_1, kappa_2 = lam_1 + mu_1, lam_2 + mu_2
phi = (r_1 / r_2) ** 2
kappa_3 = kappa_2 + phi * (kappa_1 - kappa_2) / (1 + (1 - phi) * (kappa_1 - kappa_2) / (kappa_2 + mu_2))
mu_3 = 0.3
stiffness = [material_models.get_elastic_tensor_from_lame(dim=2, lam=lam, mu=mu)
             for lam, mu in ((lam_1, mu_1), (lam_2, mu_2), (kappa_3 - mu_3, mu_3))]     # core, shell, matrix


def radius(points):
    return np.hypot(points[0] - 0.5, points[1] - 0.5)


def shell(points):
    """The geometry for the adaptation methods (two phases): 1 in the shell, 0 in the core and in the matrix."""
    return ((radius(points) > r_1) & (radius(points) < r_2)).astype(float)


def inside_shell(points):
    return (radius(points) < 0.5 * (r_1 + r_2)).astype(float)


def effective_bulk_modulus(discretization, material):
    """kappa_eff of the cell with the material index (0 core, 1 shell, 2 matrix) of every pixel [Nx, Ny], and the CG
    iterations."""
    C = discretization.get_material_data_size_field_mugrid(name='C')
    local_material = material[tuple(discretization.fft.icoords)]                # the pixels of this MPI rank
    for index, C_phase in enumerate(stiffness):
        C.s[..., local_material == index] = C_phase[..., np.newaxis, np.newaxis]

    def K_fun(u, Ku):
        discretization.apply_system_matrix_mugrid(material_data_field=C, input_field_inxyz=u, output_field_inxyz=Ku,
                                                  formulation=formulation)

    M = preconditioners.GreenJacobi(discretization, preconditioners.isotropic_identity(2), C, formulation=formulation)
    E_field = discretization.get_gradient_size_field(name='E')
    rhs = discretization.get_unknown_size_field(name='rhs')
    u = discretization.get_unknown_size_field(name='u')
    discretization.get_macro_gradient_field_mugrid(np.eye(2), E_field)           # hydrostatic strain E = I
    discretization.get_rhs_mugrid(C, E_field, rhs)
    u.s[...] = 0.0
    _, info = solvers.conjugate_gradients(discretization.communicator, discretization.field_collection, K_fun, rhs,
                                          u, M, tol=1e-10, maxiter=5000)
    stress = discretization.get_homogenized_stress_mugrid(C, u, E_field, formulation=formulation)
    return 0.25 * (stress[0, 0] + stress[1, 1]), info['iterations']


cell = domain.PeriodicUnitCell(domain_size=[1.0, 1.0], problem_type='elasticity')
errors = {'regular': [], 'snap': [], 'zecevic': []}
shown_grids = {}
rank = 0
for n in grid_sizes:
    # regular grid: the material at the pixel centres
    regular = domain.Discretization(cell, nb_of_pixels_global=(n, n), element_type='bilinear_rectangle')
    rank = regular.communicator.rank
    material = np.where(grid_adaptation.pixel_phase(regular, shell) == 1, 1,
                        np.where(grid_adaptation.pixel_phase(regular, inside_shell) == 1, 0, 2))
    kappa, iterations = effective_bulk_modulus(regular, material)
    errors['regular'].append(abs(kappa - kappa_3) / kappa_3)
    report = [f'regular {abs(kappa - kappa_3) / kappa_3:.2e} ({iterations} CG)']

    # fitted grids: the adaptation method gives the vertices and the phase (shell or not) of every pixel; a pixel
    # outside the shell is core or matrix by its centre on the fitted grid
    adapted = domain.Discretization(cell, nb_of_pixels_global=(n, n), element_type='bilinear_rectangle',
                                    grid='adapted')
    for method in (grid_adaptation.snap, grid_adaptation.zecevic):
        x, phase = method(adapted, shell, cache=cache, verbose=False)
        adapted.grid.set_grid_deformation(x, phase=phase)
        material = np.where(phase == 1, 1,
                            np.where(grid_adaptation.pixel_phase(adapted, inside_shell, x=x) == 1, 0, 2))
        kappa, iterations = effective_bulk_modulus(adapted, material)
        errors[method.__name__].append(abs(kappa - kappa_3) / kappa_3)
        report.append(f'{method.__name__} {abs(kappa - kappa_3) / kappa_3:.2e} ({iterations} CG, '
                      f'J in [{adapted.grid.min_J:.2f}, {adapted.grid.max_J:.2f}])')
        if n == 32:
            shown_grids[method.__name__] = (x - adapted.grid.regular_vertex_coordinates(), phase)
    if rank == 0:
        print(f'{n:4d}^2  relative error of kappa_eff:  ' + ',  '.join(report))

if rank == 0:
    print(f'kappa_3 (Hashin) = {kappa_3:.6f}')
    for name, error in errors.items():
        rates = np.log2(np.asarray(error[:-1]) / np.asarray(error[1:]))
        print(f'{name:8s} observed order of convergence (per halving of h): ' + ', '.join(f'{r:.2f}' for r in rates))

# figure (on rank 0: x and phase are the whole grid on every rank)
if rank == 0 and len(shown_grids) == 2:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    h = 1.0 / np.asarray(grid_sizes)
    for name, marker in (('regular', 's'), ('snap', '^'), ('zecevic', 'o')):
        axes[0].loglog(h, errors[name], marker + '-', label=name)
    axes[0].loglog(h, errors['regular'][0] * h / h[0], 'k:', linewidth=0.8, label='O(h)')
    axes[0].loglog(h, errors['zecevic'][0] * (h / h[0]) ** 2, 'k--', linewidth=0.8, label='O(h$^2$)')
    axes[0].set_xticks(h, [f'1/{n}' for n in grid_sizes])
    axes[0].minorticks_off()
    axes[0].set_xlabel('pixel size h')
    axes[0].set_ylabel(r'$|\kappa_{\rm eff} - \kappa_3| / \kappa_3$')
    axes[0].set_title("Hashin's coated cylinder: error of the bulk modulus")
    axes[0].legend()
    angle = np.linspace(0, 2 * np.pi, 400)
    for ax, (name, (d_grid, phase)) in zip(axes[1:], shown_grids.items()):
        grid_adaptation.plot_grid(ax, d_grid, phase)
        for r in (r_1, r_2):
            ax.plot(0.5 + r * np.cos(angle), 0.5 + r * np.sin(angle), 'r', linewidth=1.0)
        ax.set_title(f'{name} grid 32 x 32 (dark: shell)')
    fig.tight_layout()
    figure_folder = os.path.join(folder, 'figures', os.path.splitext(os.path.basename(__file__))[0])
    os.makedirs(figure_folder, exist_ok=True)
    fig.savefig(os.path.join(figure_folder, 'hashin_convergence.png'), dpi=150)
    print(f'figure: {os.path.join(figure_folder, "hashin_convergence.png")}')
