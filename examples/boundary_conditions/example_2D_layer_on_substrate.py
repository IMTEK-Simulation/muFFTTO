"""
A layer on a rigid substrate: periodic in x, clamped at the bottom, free on top.

Mixed periodicity: the layer (thickness 0.25) with a row of stiff inclusions repeats periodically in x (cell length
1), it is bonded to a rigid substrate (the bottom face clamped) and its top face carries a uniform shear traction.
Only the axis y has faces of its own, so the discretization adds the void frame in y only:

    body = domain.Domain([1.0, 0.25], 'elasticity', boundaries={'bottom': 'clamped', 'top': 'free'},
                         void_thickness=0.0625)     # left / right not given: periodic

The clamped dofs are one full grid line (periodic in x), so the corrected Green inverts its capacitance matrix exactly
by an FFT along the line. The material is stiffer than the reference in the inclusions (C_ref is the matrix), so the
eigenvalues of the preconditioned system are no longer bounded by 1, but the clamp costs nothing extra.

The script prints the CG iterations of the projected and the corrected Green on three grids, and draws the deformed
layer of the finest grid.

Run:  python example_2D_layer_on_substrate.py      (also with mpirun; DEVICE=gpu for the GPU)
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
C = material_models.get_elastic_tensor_from_lame(dim=2, lam=lam, mu=mu)
body = domain.Domain([1.0, 0.25], 'elasticity', boundaries={'bottom': 'clamped', 'top': 'free'},
                     void_thickness=0.0625)

for n in (32, 64, 128):
    disc = domain.Discretization(body, nb_of_pixels_global=(n, n // 4), element_type='bilinear_rectangle',
                                 device=device)
    # the layer: matrix (s = 1) with a stiff circular inclusion (s = 10) per cell, void frame (s = 0) above and below
    X = ((np.asarray(disc.fft.icoords) + 0.5) * disc.pixel_size[:, None, None] - disc.body_origin[:, None, None])
    inclusion = (X[0] - 0.5) ** 2 + (X[1] - 0.125) ** 2 < 0.08 ** 2
    stiffness = np.where(disc.body_pixel_mask(), np.where(inclusion, 10.0, 1.0), 0.0)
    s = disc.get_quad_field_scalar(name='stiffness')
    s.s[...] = xp.asarray(stiffness)[np.newaxis, np.newaxis, np.newaxis]
    material = ScaledMaterial([(s, C)])

    bc = disc.boundary_constraints()                                    # bonded to the substrate
    forces = disc.boundary_forces({'top': [1e-3, 0.0]})                 # shear on the top face

    def K(x, Kx):
        disc.apply_system_matrix_mugrid(material, x, Kx, formulation='small_strain')

    results = {}
    for name in ('projected', 'corrected'):
        if name == 'projected':
            M = bc.project_preconditioner(preconditioners.Green(disc, C, formulation='small_strain').apply)
        else:
            M = preconditioners.CorrectedGreen(disc, C, bc, formulation='small_strain').apply
        rhs, u = disc.get_unknown_size_field(name='rhs'), disc.get_unknown_size_field(name='u')
        rhs.s[...] = forces.s
        bc.apply_to_rhs(rhs, K)
        u.s[...] = 0.0
        _, info = solvers.conjugate_gradients(disc.communicator, disc.field_collection, bc.project_operator(K),
                                              rhs, u, M, tol=1e-6, maxiter=5000)
        results[name] = info['iterations']
    if disc.communicator.rank == 0:
        print(f'grid {disc.nb_of_pixels_global}: CG iterations projected Green {results["projected"]:3}, '
              f'corrected Green {results["corrected"]:3}')

# figure: the deformed layer of the finest grid (serial only), coloured by the stiffness
if disc.communicator.size == 1:
    import matplotlib.pyplot as plt

    from muFFTTO import visualization_utils

    x = visualization_utils.get_grid_coords_two_dim(disc, physical_coordinates=True)
    x_deformed = visualization_utils.get_deformed_grid_coords_two_dim(disc, np.zeros((2, 2)), u,
                                                                      physical_coordinates=True)
    scale = 0.05 / np.abs(to_host(u.s)).max()
    x_plot = x + scale * (x_deformed - x)
    fig, ax = plt.subplots(figsize=(9, 3.5))
    mesh = ax.pcolormesh(x_plot[0], x_plot[1], np.ma.masked_where(stiffness == 0, stiffness), cmap='viridis',
                         shading='flat')
    ax.set_aspect('equal')
    ax.set_title(f'layer on a rigid substrate, periodic in x, displacement x{scale:.3g} (colour: stiffness)')
    fig.colorbar(mesh, ax=ax)
    fig.tight_layout()
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures',
                          os.path.splitext(os.path.basename(__file__))[0])
    os.makedirs(folder, exist_ok=True)
    fig.savefig(os.path.join(folder, 'layer.png'), dpi=150)
    print(f'figure: {os.path.join(folder, "layer.png")}')
