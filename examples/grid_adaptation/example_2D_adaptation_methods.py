"""
The adaptation methods of muFFTTO.grid_adaptation, step by step, on a microstructure given as an image.

Every method is a function of the discretization that returns where the vertices of the local pixels go,
``x [2, nx, ny]`` (and the phase of every local pixel, if it decides it); ``disc.grid.set_grid_deformation(x)`` moves
the grid there. Under MPI every rank computes its own part. The figure shows:

1. the image: a gray micrograph (here made up: blurred disks and noise). Otsu's threshold splits its gray values into
   two classes; ``image_geometry`` makes it a geometry, the interface being the contour line at the threshold;
2. the regular grid: every pixel takes the phase at its centre (``pixel_phase``), a staircase;
3. the interface-fitted grid (``zecevic``): the nodes of the staircase move onto the interface, every pixel keeps its
   phase;
4. a graded grid (``graded``): the nodes cluster towards a point, no fitting; the phase of a pixel is the phase at its
   centre on the graded grid;
5. graded and fitted (``zecevic(..., grading=...)``): the fit is done in the graded coordinates, then the grid is
   graded, so the nodes stay on the interface.

Under every grid: J = det F, the smallest and largest over the grid, and the area of the elements in the wrong phase.

Run:  python example_2D_adaptation_methods.py      (also with mpirun; figure in figures/<script name>/)
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402

from muFFTTO import domain, grid_adaptation  # noqa: E402

nb_pixels = (32, 32)
focus = (0.3, 0.6)                                   # where the graded grids cluster their nodes

# 1. a periodic gray image of 256 x 256 pixels: bright disks on a dark matrix, blurred, with noise
rng = np.random.default_rng(3)
m = 256
i, j = np.meshgrid(np.arange(m), np.arange(m), indexing='ij')
disks = np.zeros((m, m))
for centre, radius in zip(rng.uniform(0, m, (6, 2)), rng.uniform(0.08 * m, 0.16 * m, 6)):
    di = (i - centre[0] + m / 2) % m - m / 2                               # periodic distance
    dj = (j - centre[1] + m / 2) % m - m / 2
    disks = np.maximum(disks, np.hypot(di, dj) < radius)
image = ndimage.gaussian_filter(disks, sigma=3, mode='wrap') + rng.normal(0, 0.15, (m, m))
image = ndimage.gaussian_filter(image, sigma=1.5, mode='wrap')             # a light denoising
particles = grid_adaptation.image_geometry(image)                         # phase 1 above Otsu's threshold

cell = domain.PeriodicUnitCell(domain_size=[1.0, 1.0], problem_type='elasticity')
disc = domain.Discretization(cell, nb_of_pixels_global=nb_pixels, element_type='bilinear_rectangle', grid='adapted')
X = disc.grid.regular_vertex_coordinates()          # [2, nx, ny]: the vertices of the local pixels

grids = {}
# 2. the regular grid
grids['regular grid'] = (X, grid_adaptation.pixel_phase(disc, particles))
# 3. fitted to the interface
grids['fitted (zecevic)'] = grid_adaptation.zecevic(disc, particles, verbose=False)
# 4. graded towards the focus
x_graded = grid_adaptation.graded(disc, focus=focus, strength=0.6)
grids['graded'] = (x_graded, grid_adaptation.pixel_phase(disc, particles, x=x_graded))
# 5. graded and fitted
grids['graded + fitted'] = grid_adaptation.zecevic(disc, particles, grading={'focus': focus, 'strength': 0.6},
                                                   verbose=False)

shown = {}
for name, (x, phase) in grids.items():
    disc.grid.set_grid_deformation(x, phase=phase)                         # checks J > 0
    J = f'J in [{disc.grid.min_J:.2f}, {disc.grid.max_J:.2f}]'
    shown[name] = (grid_adaptation.gather(disc, x - X), grid_adaptation.gather(disc, phase), J)   # on rank 0

if disc.communicator.rank == 0:
    quality = {}
    for name, (d_grid, phase, J) in shown.items():
        misassigned = grid_adaptation.grid_quality(d_grid, phase, particles)['misassigned_area']
        quality[name] = f'{J}, wrong phase {misassigned:.1e}'
        print(f'{name:18s} {quality[name]}')

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 5, figsize=(22, 4.9))
    axes[0].imshow(image.T, origin='lower', extent=(0, 1, 0, 1), cmap='gray')
    centres = (np.arange(m) + 0.5) / m
    axes[0].contour(centres, centres, image.T, levels=[particles.threshold], colors='r', linewidths=1.0)
    axes[0].set_title(f"image, Otsu's threshold {particles.threshold:.2f} (red)")
    for ax, (name, (d_grid, phase, _)) in zip(axes[1:], shown.items()):
        grid_adaptation.plot_grid(ax, d_grid, phase, periodic_copies=True)       # the grid and its periodic images
        ax.contour(centres, centres, image.T, levels=[particles.threshold], colors='r', linewidths=0.8)
        if 'graded' in name:
            ax.plot(*focus, '+', color='orange', markersize=14, markeredgewidth=2)
        ax.set_title(f'{name}\n{quality[name]}', fontsize=9)
    for ax in axes:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect('equal')
    fig.tight_layout()
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures',
                          os.path.splitext(os.path.basename(__file__))[0])
    os.makedirs(folder, exist_ok=True)
    fig.savefig(os.path.join(folder, 'adaptation_methods.png'), dpi=130)
    print(f'figure: {os.path.join(folder, "adaptation_methods.png")}')
