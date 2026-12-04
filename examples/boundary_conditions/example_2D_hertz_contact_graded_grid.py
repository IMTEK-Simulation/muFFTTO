"""
Hertz contact by Dirichlet conditions, on a grid graded towards the contact.

A rigid cylinder of radius R is pressed by the depth delta into an elastic layer (periodic in x, thickness H, bonded to
a rigid base: the bottom face clamped). The contact is frictionless: at a node of the surface in contact the cylinder
prescribes the vertical displacement (parabolic cylinder, as in Hertz's theory),

    u_y(x) = -delta + (x - x_c)^2 / (2 R),

and the horizontal one is free. These are Dirichlet conditions on the nodes in contact, on top of the clamp:

    contact[1][on_top] = in_contact           # the vertical displacement of the nodes in contact
    bc = disc.boundary_constraints(extra_mask=contact, extra_values=cylinder)      # clamp + contact
    reaction = bc.reactions(K, u)             # K u at the fixed dofs: the contact forces

The corrected Green keeps the FFT solve of the clamped plane and handles the contact dofs by a Schur complement.
The contact zone is not known in advance. An active set finds it: start with the nodes inside the cylinder, solve,
release the nodes that the cylinder would have to pull (a tensile reaction), add the nodes that penetrate it, repeat
until nothing changes. The contact pressure is the reaction at the nodes in contact divided by their share of the
surface.

On a regular grid the contact is a few elements wide. The adapted grid moves the nodes towards the contact: along the
surface x' = x - alpha L / (2 pi) sin(2 pi (x - x_c) / L), across the layer a tanh grading towards the surface. The
faces stay planar, so the clamp and the surface keep their meaning; ``disc.grid.set_grid_deformation`` moves the
grid, the system matrix and the corrected Green work on it unchanged. Both grids have the same number of nodes. The
script compares the half-width a (from the moments of the pressure, exact for Hertz's ellipse) and the peak pressure
with Hertz at the same load P per unit length, a^2 = 4 P R / (pi E*), p0 = 2 P / (pi a), plane strain.

Run:  python example_2D_hertz_contact_graded_grid.py      (also with mpirun)
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import numpy as np  # noqa: E402

from muFFTTO import constraints, domain, material_models, preconditioners, solvers  # noqa: E402
from muFFTTO.material_data import ScaledMaterial  # noqa: E402
from muFFTTO.tensor_operations import to_host  # noqa: E402

L, H = 1.0, 0.5                            # the layer: period and thickness
R = 1.0                                    # the cylinder
E_young, poisson = 1.0, 0.3
E_star = E_young / (1 - poisson ** 2)      # plane strain, rigid cylinder
x_c = 0.5 * L                              # the cylinder above the middle of the cell
depths = (0.001, 0.002, 0.004)             # delta: the contact half-width a grows from about L/40 to L/16
n = 128                                    # pixels along the layer (n / 2 across it)

lam, mu = material_models.get_lame_parameters(E=E_young, poisson=poisson)
C = material_models.get_elastic_tensor_from_lame(dim=2, lam=lam, mu=mu)
layer = domain.Domain([L, H], 'elasticity', boundaries={'bottom': 'clamped', 'top': 'free'}, void_thickness=L / 16)


def graded_vertices(disc, alpha=0.9, beta=2.0):
    """The vertices moved towards the contact; the faces stay planar (the frame keeps its regular rows)."""
    X = disc.grid.regular_vertex_coordinates()
    x = X.copy()
    x[0] = X[0] - alpha * L / (2 * np.pi) * np.sin(2 * np.pi * (X[0] - x_c) / L)
    s = (X[1] - disc.body_origin[1]) / H                                   # 0 at the bottom face, 1 at the top face
    x[1] = np.where((s >= 0) & (s <= 1), disc.body_origin[1] + H * np.tanh(beta * s) / np.tanh(beta), X[1])
    return x


def contact(grid):
    disc = domain.Discretization(layer, nb_of_pixels_global=(n, n // 2), element_type='bilinear_rectangle',
                                 grid=grid)
    if grid == 'adapted':
        disc.grid.set_grid_deformation(graded_vertices(disc))
    s = disc.get_quad_field_scalar(name='solid')
    s.s[...] = 0.0
    s.s[..., disc.body_pixel_mask()] = 1.0
    material = ScaledMaterial([(s, C)])

    def K(x, Kx):
        disc.apply_system_matrix_mugrid(material, x, Kx, formulation='small_strain')

    sum_all = disc.mpi_reduction.sum
    face, on_top, place = constraints.face_nodes(disc, 'top')              # the surface (all ranks), its local nodes
    segment = np.linalg.norm(np.diff(face, axis=1), axis=0)                 # periodic: the first node at the end again
    share = (0.5 * (segment + np.roll(segment, 1)))[place]                  # the surface of every local node
    x_surface = to_host(disc.get_nodal_points_coordinates().s)[0, 0][on_top]
    rows = []
    for delta in depths:
        cylinder = -delta + (x_surface - x_c) ** 2 / (2 * R)               # u_y it prescribes at the surface nodes
        in_contact = cylinder < 0                                           # start: the nodes inside the cylinder
        for active_set_iteration in range(1, 31):
            contact = np.zeros(disc.unknown_size, dtype=bool)                   # u_y of the nodes in contact
            values = np.zeros(disc.unknown_size)
            contact[1, 0][on_top] = in_contact
            values[1, 0][on_top] = cylinder
            bc = disc.boundary_constraints(extra_mask=contact, extra_values=values)       # clamp + contact
            M = preconditioners.CorrectedGreen(disc, C, bc, formulation='small_strain')
            rhs, u = disc.get_unknown_size_field(name='rhs'), disc.get_unknown_size_field(name='u')
            rhs.s[...] = 0.0
            bc.apply_to_rhs(rhs, K)
            u.s[...] = 0.0
            _, info = solvers.conjugate_gradients(disc.communicator, disc.field_collection, bc.project_operator(K),
                                                  rhs, u, M.apply, tol=1e-9, maxiter=5000)
            bc.impose_prescribed_values(u)
            reaction = to_host(bc.reactions(K, u).s)[1, 0][on_top]          # force of the cylinder on the surface
            u_y = to_host(u.s)[1, 0][on_top]
            release = in_contact & (reaction > 0)                           # the cylinder would pull
            penetrate = ~in_contact & (u_y > cylinder + 1e-12 * delta)
            if sum_all(np.asarray(float(release.sum() + penetrate.sum()))) == 0:
                break
            in_contact = (in_contact & ~release) | penetrate
        pressure = np.where(in_contact, -reaction / share, 0.0)
        P = float(sum_all(np.asarray(float(np.sum(pressure * share)))))     # the load per unit length
        a_hertz = np.sqrt(4 * P * R / (np.pi * E_star))
        p0_hertz = 2 * P / (np.pi * a_hertz)
        moment = float(sum_all(np.asarray(float(np.sum(pressure * share * (x_surface - x_c) ** 2)))))
        a = 2 * np.sqrt(moment / P)
        p_max = float(disc.mpi_reduction.max(np.asarray(float(pressure.max(initial=0.0)))))
        nodes = int(sum_all(np.asarray(float(in_contact.sum()))))
        h_min = float(segment.min())
        rows.append((delta, P, a / a_hertz, p_max / p0_hertz, a_hertz / h_min, nodes, active_set_iteration,
                     info['iterations']))
        if disc.communicator.rank == 0:
            print(f'{grid:8} delta {delta:.3f}: P = {P:.3e}, a / a_Hertz = {a / a_hertz:.4f}, '
                  f'p_max / p0_Hertz = {p_max / p0_hertz:.4f} | a_Hertz = {a_hertz / h_min:4.1f} h_min, '
                  f'{nodes} nodes in contact | {active_set_iteration} active-set iterations, '
                  f'CG {info["iterations"]} ({M.solver} capacitance solve)', flush=True)
    return disc, u, x_surface, pressure, a_hertz, p0_hertz


results = {grid: contact(grid) for grid in ('regular', 'adapted')}

# figure (serial only): the graded grid at the contact and the pressure of both grids against Hertz
if results['adapted'][0].communicator.size == 1:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    from muFFTTO import visualization_utils

    fig, (ax_grid, ax_p) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={'width_ratios': [1.1, 1]})
    disc, u, x_surface, pressure, a_hertz, p0_hertz = results['adapted']
    x = visualization_utils.get_grid_coords_two_dim(disc, physical_coordinates=True)
    body = disc.body_pixel_mask()
    ax_grid.pcolormesh(x[0], x[1], np.ma.masked_where(~body, np.ones(body.shape)), cmap='Blues', vmin=0, vmax=3,
                       edgecolors='0.45', lw=0.2)
    top = disc.body_origin[1] + H
    xi = np.linspace(x_c - 3 * a_hertz, x_c + 3 * a_hertz, 200)
    ax_grid.plot(xi, top + (xi - x_c) ** 2 / (2 * R) + 0.02 * a_hertz, color='#333333', lw=1.5)
    ax_grid.plot([x_c - a_hertz, x_c + a_hertz], [top, top], color='#f47230', lw=3, solid_capstyle='butt')
    ax_grid.set_xlim(x_c - 3 * a_hertz, x_c + 3 * a_hertz)
    ax_grid.set_ylim(top - 2.5 * a_hertz, top + 0.5 * a_hertz)
    ax_grid.set_aspect('equal')
    ax_grid.set_title('graded grid at the contact (orange: Hertz contact width, line: cylinder)', fontsize=9)
    ax_grid.set_xticks([])
    ax_grid.set_yticks([])
    xi = np.linspace(-1.3, 1.3, 400)
    ax_p.plot(xi, np.sqrt(np.clip(1 - xi ** 2, 0, None)), color='#333333', lw=1.5, label='Hertz')
    for grid, color, fill in (('regular', '#f47230', 'none'), ('adapted', '#257de0', '#257de0')):
        disc, u, x_surface, pressure, a_hertz, p0_hertz = results[grid]
        near = np.abs(x_surface - x_c) < 1.3 * a_hertz
        ax_p.plot((x_surface[near] - x_c) / a_hertz, pressure[near] / p0_hertz, 'o', ms=4, mfc=fill, mec=color,
                  label=f'{grid} grid, {n} x {n // 2} pixels')
    ax_p.set_xlabel('x / a_Hertz')
    ax_p.set_ylabel('pressure / p0_Hertz')
    ax_p.set_title(f'contact pressure at the depth {depths[-1]} against Hertz at the same load', fontsize=9)
    ax_p.legend(frameon=False, fontsize=8)
    ax_p.grid(color='#e7e7e7', lw=0.6)
    fig.tight_layout()
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures',
                          os.path.splitext(os.path.basename(__file__))[0])
    os.makedirs(folder, exist_ok=True)
    fig.savefig(os.path.join(folder, 'hertz_contact.png'), dpi=150)
    print(f'figure: {os.path.join(folder, "hertz_contact.png")}')
