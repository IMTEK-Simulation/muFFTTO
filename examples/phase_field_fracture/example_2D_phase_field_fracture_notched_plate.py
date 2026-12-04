"""
Phase-field fracture of a notched plate pulled at its top face (single-edge-notched tension)
===========================================================================================

The benchmark of Miehe, Hofacker & Welschinger (2010): a square plate of side 1 mm with a horizontal notch from the
left face to the centre, plane strain, lambda = 121.15 kN/mm^2, mu = 80.77 kN/mm^2, Gc = 2.7e-3 kN/mm, AT2 with
l = 0.015 mm. The bottom face is clamped, the top face is held by a grip that moves up by delta. The crack runs
from the notch tip to the right face.

The plate is a body with faces (:class:`muFFTTO.domain.Domain`), the grips are Dirichlet conditions:

    plate = domain.Domain([1, 1], 'elasticity', boundaries={'bottom': 'clamped', 'top': 'clamped',
                                                            'left': 'free', 'right': 'free'}, void_thickness=...)
    bc = disc_u.boundary_constraints()                        # both grips, u = 0
    bc.set_prescribed_values(delta * pull)                    # u = (0, delta) on the top face, every load step
    M_u = preconditioners.CorrectedGreen(disc_u, C_0, bc)     # Green operator of the clamped reference plate

Staggered scheme of the 'hybrid' formulation (Ambati, Gerasimov & De Lorenzis 2015), as in
``example_2D_phase_field_fracture_AT1_AT2.py``, per load step delta:

    1. elasticity:  Q K(d) Q u = -Q K(d) u_D,  K(d) = B^T W g(d) s(x) C_0 B        (CG, corrected Green)
    2. history:     H = max(H_{n-1}, psi^+(eps))                                    (spectral split)
    3. damage:      [Gc l B^T W s B + N^T W s (Gc / l + 2 H) N] d = N^T W s 2 H    (CG, Green)
    repeat 1-3 until max |d - d_old| < tol.

s(x) is 1 in the material and 0 in the notch and in the void frame around the plate: the damage equation holds in
the material only, with the natural boundary condition on all its faces. The displacement and the damage live on
two discretizations of the same grid (a vector and a scalar field).

Grids. The notch is the row of pixels just below the crack path y = 1/2, left of the centre. On the regular grid
the pixels are h = 1/N; the adapted grid (the same number of nodes) moves the rows towards the crack path,

    y = s - alpha / (2 pi) sin(2 pi (s - 1/2)),    s in [0, 1] the regular row,  alpha = 3/4,

so the rows are h/4 apart at the crack (and the notch is h/4 thick) and 7h/4 at the grips; the faces stay planar.

Check: Griffith. A crack of length a in a plate held by its grips starts to grow when the energy release rate
G = F^2 / 2 dC/da reaches the toughness, C(a) = delta / F the compliance. The script computes C(a) by elastic solves
with the notch one pixel shorter and longer (the same grid, no damage), and the toughness that the grid dissipates:
the crack energy Gamma = int Gc / 2 (d^2 / l + l |grad d|^2) dx in a band along the crack path at the end,
divided by the length of the crack.
That gives the force at which Griffith's crack starts, F_c = sqrt(2 Gamma / (1 - a) / C'(a)), to compare with the
peak of the force-displacement curve. On a grid AT2 dissipates more than Gc (about Gc (1 + h / (2 l)) with h the
spacing across the crack): the graded grid brings it closer to Gc with the same number of nodes.

With 64 x 64 pixels the regular grid (h about l) dissipates 1.6 Gc, and its peak, 0.72 kN, is 13 % below Griffith
with that toughness. The graded grid (h / 4 across the crack) dissipates 1.17 Gc, and its peak, 0.70 kN at
delta = 5.4e-3 mm, is Griffith's force with that toughness: the same peak as the regular grid of 128 x 128 pixels
(0.69 kN, 1.32 Gc). Zhou et al. (2019, arXiv:1902.05922) show the crack of this test with l = 0.015 mm running
between delta = 5.3e-3 and 5.8e-3 mm.

The step in which the crack runs through the plate needs hundreds of staggered iterations; at the limit
(500) the step is accepted and the following steps finish the crack.

Run (environment variables, defaults in brackets):
    N [64] pixels per side,  GRIDS [regular,adapted]
    python example_2D_phase_field_fracture_notched_plate.py
    mpirun -n 4 python example_2D_phase_field_fracture_notched_plate.py
"""
import os
import time

import numpy as np

from muFFTTO import constraints, domain, material_models, phase_field_fracture, preconditioners, solvers
from muFFTTO.material_data import ScaledMaterial
from muFFTTO.tensor_operations import to_host

# ----------------------------------------------------------------------------------------------------------------
# Parameters (mm, kN)
# ----------------------------------------------------------------------------------------------------------------
N = int(os.environ.get('N', 64))                      # pixels per side of the plate
grids = os.environ.get('GRIDS', 'regular,adapted').split(',')
side = 1.0
notch_length = 0.5
lam_0, mu_0 = 121.15, 80.77
Gc, length_scale = 2.7e-3, 0.015
k_residual = 1e-4                                     # g(d) = (1 - d)^2 + k
alpha = 0.75                                          # grading of the adapted grid: rows h (1 - alpha) at the crack
split = 'spectral'
loads = np.concatenate([np.arange(1, 19) * 2.5e-4,                   # delta: elastic up to 4.5e-3 mm,
                        4.5e-3 + np.arange(1, 101) * 2.5e-5])        # then small steps through the crack growth
staggered_tol, max_staggered_iterations = 1e-3, 500
cg_tol = 1e-6

C_0 = material_models.get_elastic_tensor_from_lame(dim=2, lam=lam_0, mu=mu_0)        # plane strain
plate = domain.Domain([side, side], 'elasticity', void_thickness=side / 32,
                      boundaries={'bottom': 'clamped', 'top': 'clamped', 'left': 'free', 'right': 'free'})
plate_damage = domain.Domain([side, side], 'conductivity', void_thickness=side / 32,       # the same frame:
                             boundaries={'bottom': 'free', 'top': 'free', 'left': 'free', 'right': 'free'})  # same grid


def graded_vertices(disc):
    """The rows of the plate moved towards the crack path y = 1/2; the faces and the frame stay where they are."""
    X = disc.grid.regular_vertex_coordinates()
    x = X.copy()
    s = (X[1] - disc.body_origin[1]) / side                     # 0 at the bottom face, 1 at the top face
    graded = s - alpha / (2 * np.pi) * np.sin(2 * np.pi * (s - 0.5))
    x[1] = np.where((s >= 0) & (s <= 1), disc.body_origin[1] + side * graded, X[1])
    return x


def material_pixels(disc, notch_pixels):
    """s(x) per pixel: the plate without the notch (the row below y = 1/2, from the left face)."""
    ix, iy = np.asarray(disc.fft.icoords)                       # global pixel indices of the local pixels
    i0, j0 = disc.body_pixel_offset
    notch = (iy == j0 + N // 2 - 1) & (ix < i0 + notch_pixels)
    return disc.body_pixel_mask() & ~notch


def fracture(grid):
    disc_u = domain.Discretization(plate, nb_of_pixels_global=(N, N), element_type='bilinear_rectangle', grid=grid)
    disc_d = domain.Discretization(plate_damage, nb_of_pixels_global=(N, N), element_type='bilinear_rectangle',
                                   grid=grid)
    if grid == 'adapted':
        x = graded_vertices(disc_u)
        disc_u.grid.set_grid_deformation(x)
        disc_d.grid.set_grid_deformation(x)
    comm, sum_all = disc_u.communicator, disc_u.mpi_reduction.sum
    nb_q = len(disc_u.quadrature_weights)

    # ---- elasticity: the plate held by its grips -----------------------------------------------------------------
    scale = disc_u.get_quad_field_scalar(name='scale')                  # g(d) s(x) at the quadrature points
    material = ScaledMaterial([(scale, C_0)])

    def K_u(x, Kx):
        disc_u.apply_system_matrix_mugrid(material, x, Kx, formulation='small_strain')

    bc = disc_u.boundary_constraints()                                  # bottom and top face clamped
    top = constraints.face_node_mask(disc_u, 'top', through_void=True)  # the nodes of the top grip
    pull = np.zeros(disc_u.unknown_size)
    pull[1][top] = 1.0                                                  # u_y = 1 on the top face
    M_u = preconditioners.CorrectedGreen(disc_u, C_0, bc, formulation='small_strain')
    u, rhs_u = disc_u.get_unknown_size_field(name='u'), disc_u.get_unknown_size_field(name='rhs_u')
    strain = disc_u.get_gradient_size_field(name='strain')

    def solve_elasticity(delta):
        """u for the top grip at delta (warm start from the last u); returns the force of the grip and CG its"""
        bc.set_prescribed_values(delta * pull)
        rhs_u.s[...] = 0.0
        bc.apply_to_rhs(rhs_u, K_u)
        _, info = solvers.conjugate_gradients(comm, disc_u.field_collection, bc.project_operator(K_u), rhs_u, u,
                                              M_u.apply, tol=cg_tol)
        bc.impose_prescribed_values(u)
        force = float(sum_all(np.asarray(to_host(bc.reactions(K_u, u).s)[1][top].sum())))
        return force, info['iterations']

    # ---- Griffith: the compliance C(a) of the plate with the notch one pixel shorter and longer --------------------
    a_pixels = round(notch_length * N)
    compliance = []
    for notch_pixels in (a_pixels - 1, a_pixels + 1):
        scale.s[...] = material_pixels(disc_u, notch_pixels)
        u.s[...] = 0.0
        compliance.append(1.0 / solve_elasticity(1.0)[0])
    dC_da = (compliance[1] - compliance[0]) / (2 * side / N)

    # ---- damage: the material of the plate, no notch ---------------------------------------------------------------
    solid = material_pixels(disc_u, a_pixels)                           # s(x) per pixel
    solid_q = np.broadcast_to(solid, (nb_q,) + solid.shape).astype(float)
    density = phase_field_fracture.CrackDensity('AT2', Gc, length_scale)
    damage = disc_d.get_unknown_size_field(name='damage')
    damage_old = disc_d.get_unknown_size_field(name='damage_old')
    rhs_d = disc_d.get_unknown_size_field(name='rhs_d')
    damage_q = disc_d.get_quad_field_scalar(name='damage_q')
    history = disc_d.get_quad_field_scalar(name='history')
    history_n = disc_d.get_quad_field_scalar(name='history_n')
    grad_d = disc_d.get_gradient_size_field(name='grad_d')
    work_d = (disc_d.get_gradient_size_field(name='work_gradient'), disc_d.get_quad_field_scalar(name='work_quad'),
              disc_d.get_unknown_size_field(name='work_nodal'))

    def K_d(x, Kx):
        density.apply_operator(disc_d, x, Kx, density.reaction_field(history.s), *work_d, solid_q=solid_q)

    def K_d_reference(input_field_inxyz, output_field_inxyz):    # the homogeneous damage operator (H = 0)
        density.apply_operator(disc_d, input_field_inxyz, output_field_inxyz, density.preconditioner_reaction,
                               *work_d)

    M_d = preconditioners.Green(disc_d, operator=K_d_reference, invert_zero_mode=True, name='green_damage')

    def update_material():
        """scale = g(d) s(x), d interpolated to the quadrature points"""
        disc_d.apply_N_operator_mugrid(damage, damage_q)
        scale.s[0, 0] = phase_field_fracture.degradation(damage_q.s[0, 0], k_residual) * solid_q

    def tensile_energy():
        """psi^+ of the strain of u, with the Lame parameters of s(x) C_0"""
        disc_u.apply_gradient_operator_symmetrized_mugrid(u_inxyz=u, grad_u_ijqxyz=strain)
        return phase_field_fracture.elastic_energy(strain.s, lam_0 * solid_q, mu_0 * solid_q, split=split)[1]

    y_q = to_host(disc_d.get_quad_points_coordinates().s)[1]
    crack_band = np.abs(y_q - (disc_d.body_origin[1] + side / 2)) < 0.1          # the crack path +- 0.1 mm

    def crack_energy():
        """Gamma = int Gc / 2 (d^2 / l + l |grad d|^2) s dx over the band of the crack (AT2 also damages the
        rest of the plate a little: d of a few per cent where it is stretched, which is not the crack)"""
        disc_d.apply_N_operator_mugrid(damage, damage_q)
        disc_d.apply_gradient_operator_mugrid(u_inxyz=damage, grad_u_ijqxyz=grad_d)
        energy = density.energy_density(damage_q.s[0, 0], grad_d.s[0]) * solid_q * crack_band
        return float(disc_d.integrate_over_cell(energy[np.newaxis, np.newaxis])[0, 0])

    # ---- load steps, staggered scheme ------------------------------------------------------------------------------
    u.s[...] = 0.0
    damage.s[...] = 0.0
    history.s[...] = 0.0
    history_n.s[...] = 0.0
    update_material()
    curve, cg_u, cg_d, start = [(0.0, 0.0)], 0, 0, time.time()
    for step, delta in enumerate(loads):
        for stagger in range(max_staggered_iterations):
            force, iterations = solve_elasticity(delta)                                       # 1. elasticity
            cg_u += iterations
            phase_field_fracture.update_history(history.s[0, 0], history_n.s[0, 0], tensile_energy())   # 2. history
            density.rhs(disc_d, history.s, rhs_d, work_d[1], solid_q=solid_q)                 # 3. damage
            damage_old.s[...] = damage.s
            _, info = solvers.conjugate_gradients(comm, disc_d.field_collection, K_d, rhs_d, damage, M_d.apply,
                                                  tol=cg_tol)
            cg_d += info['iterations']
            update_material()
            if float(disc_d.mpi_reduction.max(np.abs(damage.s - damage_old.s))) < staggered_tol:
                break
        history_n.s[...] = history.s
        force, _ = solve_elasticity(delta)                    # the force of the converged damage
        curve.append((delta, force))
        if comm.rank == 0:
            print(f'{grid:8} step {step:3d}  delta = {delta:.5f} mm  F = {force:.4f} kN  '
                  f'staggered iterations {stagger + 1}'
                  + (' (not converged: the next steps go on)' if stagger + 1 == max_staggered_iterations else ''),
                  flush=True)

    curve = np.array(curve)
    toughness = crack_energy() / (side - notch_length)        # the energy per crack length that the grid dissipates
    F_griffith = np.sqrt(2 * toughness / dC_da)
    peak = curve[np.argmax(curve[:, 1])]
    if comm.rank == 0:
        print(f'{grid}: {time.time() - start:.0f} s, CG iterations: elasticity {cg_u}, damage {cg_d}\n'
              f'  peak F = {peak[1]:.4f} kN at delta = {peak[0]:.5f} mm\n'
              f'  dissipated toughness Gamma / (1 - a) = {toughness:.3e} kN/mm = {toughness / Gc:.3f} Gc\n'
              f'  Griffith with this toughness: F_c = {F_griffith:.4f} kN '
              f'(with Gc: {np.sqrt(2 * Gc / dC_da):.4f} kN); peak / F_c = {peak[1] / F_griffith:.3f}', flush=True)
    return dict(disc=disc_d, damage=damage, solid=solid, curve=curve, F_griffith=F_griffith,
                F_griffith_Gc=np.sqrt(2 * Gc / dC_da), toughness=toughness)


results = {grid: fracture(grid) for grid in grids}

# ----------------------------------------------------------------------------------------------------------------
# Figure (serial): the crack on the adapted grid, the force against the grip displacement
# ----------------------------------------------------------------------------------------------------------------
if next(iter(results.values()))['disc'].communicator.size == 1:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    from muFFTTO import visualization_utils

    colors = {'regular': '#f47230', 'adapted': '#257de0'}
    fig, (ax_d, ax_tip, ax_F) = plt.subplots(1, 3, figsize=(15.5, 4.8), gridspec_kw={'width_ratios': [1, 1, 1.25]})
    shown = 'adapted' if 'adapted' in results else grids[0]
    r = results[shown]
    disc = r['disc']
    i0, j0 = disc.body_pixel_offset
    corners, body = np.s_[i0:i0 + N + 1, j0:j0 + N + 1], np.s_[i0:i0 + N, j0:j0 + N]
    x = visualization_utils.get_grid_coords_two_dim(disc, physical_coordinates=True)
    x = x[(slice(None),) + corners] - disc.body_origin[:, None, None]                 # the plate from 0 to 1 mm
    d = np.pad(to_host(r['damage'].s)[0, 0], ((0, 1), (0, 1)), mode='wrap')[corners]  # at the nodes of the plate
    d_pixel = np.ma.masked_where(~r['solid'][body], (d[:-1, :-1] + d[1:, :-1] + d[:-1, 1:] + d[1:, 1:]) / 4)
    for ax, edges in ((ax_d, 'none'), (ax_tip, '0.7')):                              # white: the notch
        mesh = ax.pcolormesh(x[0], x[1], d_pixel, cmap='inferno_r', vmin=0, vmax=1, edgecolors=edges, lw=0.2)
        ax.set_aspect('equal')
    window = (0.4, 0.4, 0.3, 0.2)                                                       # x, y, width, height
    ax_d.add_patch(plt.Rectangle(window[:2], *window[2:], fill=False, ec='#257de0', lw=1.2))
    ax_tip.set_xlim(window[0], window[0] + window[2])
    ax_tip.set_ylim(window[1], window[1] + window[3])
    ax_d.set_title(f'damage at delta = {loads[-1] * 1e3:.1f}e-3 mm ({shown} grid, {N} x {N} pixels)', fontsize=10)
    ax_tip.set_title('the notch tip: rows h / 4 apart at the crack' if shown == 'adapted'
                     else 'at the notch tip', fontsize=10)
    ax_d.set_xlabel('x [mm]')
    ax_tip.set_xlabel('x [mm]')
    ax_d.set_ylabel('y [mm]')
    fig.colorbar(mesh, ax=ax_tip, fraction=0.046, pad=0.03, label='damage d')
    for grid, r in results.items():
        ax_F.plot(r['curve'][:, 0] * 1e3, r['curve'][:, 1], '-', color=colors.get(grid, 'k'), lw=1.8,
                  label=f'{grid} grid (dissipates {r["toughness"] / Gc:.2f} Gc)')
        ax_F.axhline(r['F_griffith'], color=colors.get(grid, 'k'), lw=1, ls='--')
    ax_F.axhline(next(iter(results.values()))['F_griffith_Gc'], color='#333333', lw=1, ls=':',
                 label='Griffith with Gc')
    ax_F.plot([], [], '--', color='#666666', lw=1, label='Griffith with the dissipated toughness')
    ax_F.set_xlabel('displacement of the top grip delta [1e-3 mm]')
    ax_F.set_ylabel('force F [kN per mm thickness]')
    ax_F.set_title(f'AT2, l = {length_scale} mm, {split} split, {N} x {N} pixels', fontsize=10)
    ax_F.legend(frameon=False, fontsize=8, loc='lower right', bbox_to_anchor=(0.8, 0.02))
    ax_F.grid(color='#e7e7e7', lw=0.6)
    fig.tight_layout()
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures',
                          os.path.splitext(os.path.basename(__file__))[0])
    os.makedirs(folder, exist_ok=True)
    fig.savefig(os.path.join(folder, 'notched_plate.png'), dpi=150)
    print(f'figure: {os.path.join(folder, "notched_plate.png")}')
