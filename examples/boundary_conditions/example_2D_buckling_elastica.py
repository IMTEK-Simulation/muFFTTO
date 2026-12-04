"""
Euler buckling and the elastica: a column clamped at both ends and compressed by a prescribed displacement.

The column (width W, length L = 20 W, plane strain, neo-Hooke, finite strain) is a body with faces: the bottom face is
clamped (u = 0), the top face is clamped and moved down by delta, u = (0, -delta) (Dirichlet conditions), and the
sides are free:

    column = domain.Domain([W, L], 'elasticity', boundaries={'bottom': 'clamped', 'top': 'clamped',
                                                             'left': 'free', 'right': 'free'}, void_thickness=h)

A perfect column stays straight until Euler's load P_cr = 4 pi^2 E' I / L^2 (both ends clamped; E' = E / (1 - nu^2),
I = W^3 / 12 per unit depth), then it buckles. The adapted grid gives it a small imperfection: the grid bends the
column by W / 200 in the shape of the first mode, x' = x + a (1 - cos(2 pi y / L)) / 2 (the clamped faces stay
planar). Beyond the Euler load the column follows Euler's elastica, the exact solution of an inextensible elastic
rod at large deflection. With the modulus k of the complete elliptic integrals K(k) and E(k):

    P / P_cr = (2 K(k) / pi)^2,     end shortening Delta / L = 2 (1 - E(k) / K(k)),     mid deflection w / L = k / K(k),

and the column shortens in addition by P L / (E' W) under the axial force.

Method: Q2 elements, energy, gradient and Hessian of the neo-Hookean body on the adapted grid (the void frame has no
material and its nodes that touch no body element are fixed), the Hessian assembled from the tangent
(sparse_assembly), a trust-region Newton method with exact subproblems (sparse direct solver) with the clamped dofs
fixed. The load P is the reaction at the top face.

Run:  python example_2D_buckling_elastica.py        (serial, a few minutes; figure and video in figures/)
"""
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import numpy as np  # noqa: E402
from scipy.special import ellipe, ellipk  # noqa: E402

from muFFTTO import direct_solvers, domain, solvers_nonlinear, sparse_assembly  # noqa: E402

# ---- the column ------------------------------------------------------------------------------------------------------
W, L = 0.05, 1.0                      # width and length
n_w = 6                               # pixels across the width (Q2 elements); n_w * L / W along the length
E_young, poisson = 1.0, 0.3
imperfection = W / 200                # amplitude of the first mode in the grid
delta_max = 0.4 * L                   # the end shortening at the last step

h = W / n_w
n_l = round(L / h)
mu = E_young / (2 * (1 + poisson))
lam = E_young * poisson / ((1 + poisson) * (1 - 2 * poisson))        # plane strain
E_prime = E_young / (1 - poisson ** 2)
P_cr = 4 * np.pi ** 2 * E_prime * W ** 3 / 12 / L ** 2              # Euler, both ends clamped
delta_cr = P_cr * L / (E_prime * W)                                  # the shortening when the column buckles

column = domain.Domain([W, L], 'elasticity',
                       boundaries={'bottom': 'clamped', 'top': 'clamped', 'left': 'free', 'right': 'free'},
                       void_thickness=h)
disc = domain.Discretization(column, nb_of_pixels_global=(n_w, n_l), element_type='biquadratic_rectangle',
                             grid='adapted')
x0, y0 = disc.body_origin

# the imperfection: the grid bends the column in the shape of the first mode
X = disc.grid.regular_vertex_coordinates()
x = X.copy()
s = np.clip((X[1] - y0) / L, 0.0, 1.0)
x[0] += 0.5 * imperfection * (1 - np.cos(2 * np.pi * s))
disc.grid.set_grid_deformation(x)

# ---- energy, gradient and Hessian of the body (no material in the void frame) ----------------------------------------
w_q = np.asarray(disc.quadrature_weights)
body = np.broadcast_to(disc.body_pixel_mask(), (len(w_q),) + disc.body_pixel_mask().shape)   # [q, x, y]
mu_q, lam_q = np.where(body, mu, 0.0), np.where(body, lam, 0.0)
identity = np.eye(2)[:, :, None, None, None]
u_f = disc.get_unknown_size_field(name='u')
g_f = disc.get_displacement_gradient_sized_field(name='grad_u')
p_f = disc.get_displacement_gradient_sized_field(name='stress')
r_f = disc.get_unknown_size_field(name='forces')
state = {}


def inverse_transposed(M):
    determinant = M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]
    return np.stack([np.stack([M[1, 1], -M[1, 0]]), np.stack([-M[0, 1], M[0, 0]])]) / determinant


def deformation_gradient(u_flat):
    """F = I + grad_x u on the body (the library gives the physical gradient on the adapted grid); I in the void"""
    u_f.s[...] = u_flat.reshape(u_f.s.shape)
    disc.apply_gradient_operator_mugrid(u_inxyz=u_f, grad_u_ijqxyz=g_f)
    return np.where(body, np.asarray(g_f.s) + identity, identity)


def neo_hooke(F):
    """W = mu/2 (F:F - 2) - mu ln J + lam/2 (ln J)^2 and P = dW/dF"""
    J = F[0, 0] * F[1, 1] - F[0, 1] * F[1, 0]
    if J.min() <= 0:
        raise RuntimeError('inverted element')
    F_inv_T, ln_J = inverse_transposed(F), np.log(J)
    state.update(F=F, F_inv_T=F_inv_T, ln_J=ln_J, J=J)
    P = mu_q * (F - F_inv_T) + lam_q * ln_J * F_inv_T
    return P, 0.5 * mu_q * (np.einsum('ij...,ij...->...', F, F) - 2) - mu_q * ln_J + 0.5 * lam_q * ln_J ** 2


def tangent(dF):
    """dP = dP/dF : dF at the state of the last neo_hooke call"""
    F_inv_T, ln_J = state['F_inv_T'], state['ln_J']
    A = np.einsum('ik...,lk...,lj...->ij...', F_inv_T, dF, F_inv_T)               # F^-T dF^T F^-T
    return mu_q * (dF + A) + lam_q * (np.einsum('ij...,ij...->...', F_inv_T, dF) * F_inv_T - ln_J * A)


def nodal_forces(P):
    """B_x^T W_x P: the internal forces of a first Piola-Kirchhoff stress (pushed by the library)"""
    p_f.s[...] = P
    disc.apply_gradient_transposed_operator_mugrid(gradient_field_ijqxyz=p_f, div_u_fnxyz=r_f, apply_weights=True)
    return np.asarray(r_f.s).ravel().copy()


J_grid = np.asarray(disc.grid.J.s)
INADMISSIBLE = 1e30


def fun(u_flat):
    try:
        P, energy_density = neo_hooke(deformation_gradient(u_flat))
    except RuntimeError:
        return INADMISSIBLE, np.zeros_like(u_flat)
    return float(np.sum(energy_density * J_grid * w_q[:, None, None])), nodal_forces(P)


assembly = sparse_assembly.SparseAssembly(disc)


def hessian(u_flat):
    neo_hooke(deformation_gradient(u_flat))
    return assembly.assemble(tangent)


# ---- the Dirichlet conditions: the clamped faces (whole grid rows), the top one moved down; the void nodes fixed ----
bc = disc.boundary_constraints(prescribed={'top': [0.0, -1.0]}, fix_void_nodes=True)    # u_D for delta = 1
fixed = bc.fixed_unknowns                           # flat indices into u_f.s.ravel(): the fixed unknowns
unit = disc.get_unknown_size_field(name='unit_load')
unit.s[...] = 0.0
bc.impose_prescribed_values(unit)
moved_down = np.asarray(unit.s).ravel().copy()      # u on the fixed dofs = delta * moved_down
in_top_row = np.zeros(u_f.s.shape, dtype=bool)
in_top_row[1][disc.face_node_mask('top')] = True    # the top face of the body (y components): the load
with disc.regular_grid():
    nodes = np.asarray(disc.get_nodal_points_coordinates().s)                       # [dim, n, x, y], regular grid
centre = np.unravel_index(np.argmin((nodes[0] - (x0 + W / 2)) ** 2 + (nodes[1] - (y0 + L / 2)) ** 2),
                          nodes.shape[1:])
positions = np.asarray(disc.get_nodal_points_coordinates().s)                       # with the imperfection

# ---- load steps: delta = end shortening ------------------------------------------------------------------------------
steps = np.unique(np.concatenate([np.linspace(0.0, 0.9 * delta_cr, 6), np.linspace(0.9 * delta_cr, 1.5 * delta_cr, 25),
                                  np.geomspace(1.5 * delta_cr, delta_max, 90)]))[1:]
solver = direct_solvers.symmetric_solver('auto')
u_now, u_before, delta_now, delta_before = np.zeros(u_f.s.size), np.zeros(u_f.s.size), 0.0, 0.0
gtol = 1e-7 * P_cr / n_w
history = []
t0 = time.time()
print(f'column {W} x {L} (L / W = {L / W:.0f}), Q2 {n_w} x {n_l}, imperfection W/{W / imperfection:.0f}: '
      f'P_cr = {P_cr:.4e}, delta_cr = {delta_cr:.4e}', flush=True)
for delta in steps:
    ratio = (delta - delta_now) / max(delta_now - delta_before, 1e-30) if history else 0.0
    start = u_now + min(ratio, 2.0) * (u_now - u_before)                    # secant predictor
    start[fixed] = delta * moved_down[fixed]
    result = solvers_nonlinear.trust_region_exact(fun, start, hessian, gtol=gtol, maxiter=200, delta0=0.05,
                                                  delta_max=0.5, fixed=fixed, solver=solver)
    if not result.success:
        print(f'delta {delta:.4e}: {result.message}; stop', flush=True)
        break
    u_before, u_now, delta_before, delta_now = u_now, result.x.copy(), delta_now, delta
    P_now, _ = neo_hooke(deformation_gradient(u_now))
    load = -float(nodal_forces(P_now)[in_top_row.ravel()].sum())
    u = u_now.reshape(u_f.s.shape)
    deflection = positions[0][centre] + u[0][centre] - (x0 + W / 2)
    current = positions + u                                                          # [dim, n, x, y]
    F = state['F']
    t = F[:, 1] / np.linalg.norm(F[:, 1], axis=0)                              # the deformed axis of the column
    cauchy = np.einsum('ik...,jk...->ij...', P_now, F) / state['J']
    fibre = np.einsum('i...,ij...,j...->...', t, cauchy, t)                     # stress along the deformed axis
    history.append(dict(delta=delta, load=load, deflection=deflection, current=current.copy(), fibre=fibre.copy(),
                        negative=result.negative_eigenvalues, iterations=result.nit))
    print(f'delta / L = {delta / L:.4f} (delta / delta_cr = {delta / delta_cr:5.2f}): P / P_cr = {load / P_cr:.4f}, '
          f'w / L = {deflection / L:+.4f}, TR its {result.nit:3}, negative eigenvalues {result.negative_eigenvalues} '
          f'| {time.time() - t0:.0f} s', flush=True)

# ---- Euler's elastica -----------------------------------------------------------------------------------------------
k = np.linspace(1e-4, 0.92, 400)
K, E = ellipk(k ** 2), ellipe(k ** 2)
elastica_load = (2 * K / np.pi) ** 2                                            # P / P_cr
elastica_delta = 2 * (1 - E / K) * L + elastica_load * P_cr * L / (E_prime * W)    # bending + axial shortening
elastica_deflection = k / K                                                      # w / L

last = history[-1]
at = np.argmin(np.abs(elastica_delta - last['delta']))
print(f"at delta / L = {last['delta'] / L:.2f}: P / P_cr {last['load'] / P_cr:.4f} (elastica {elastica_load[at]:.4f}), "
      f"w / L {abs(last['deflection']) / L:.4f} (elastica {elastica_deflection[at]:.4f})")

# ---- figure and video: the column coloured by the stress along it, P and w against the elastica ----------------------
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import animation  # noqa: E402

BLUE, ORANGE, INK, GREY, HAIR = '#257de0', '#f47230', '#333333', '#666666', '#e7e7e7'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': GREY, 'axes.labelcolor': INK, 'xtick.color': GREY,
                     'ytick.color': GREY, 'axes.titlecolor': INK})
i0, j0 = disc.body_pixel_offset
in_pixel = ((0, 0), (1, 0), (0, 1), (1, 1))          # the Q2 nodes of a pixel, in half pixels


def all_nodes(current):
    """the Q2 nodes of the body as one grid [2, 2 n_w + 1, 2 n_l + 1] (corner, mid-edge and centre nodes)"""
    grid = np.zeros((2, 2 * current.shape[2], 2 * current.shape[3]))
    for node, (ox, oy) in enumerate(in_pixel):
        grid[:, ox::2, oy::2] = current[:, node]
    return grid[:, 2 * i0:2 * (i0 + n_w) + 1, 2 * j0:2 * (j0 + n_l) + 1]


def quarter_pixels(fibre):
    """the stress on the 2 x 2 quarters of every body pixel, from its 3 x 3 quadrature points"""
    q = fibre.reshape(3, 3, *fibre.shape[1:])[:, :, i0:i0 + n_w, j0:j0 + n_l]          # [y, x] points per pixel
    out = np.zeros((2 * n_w, 2 * n_l))
    for a, xs in enumerate(((0, 1), (1, 2))):
        for b, ys in enumerate(((0, 1), (1, 2))):
            out[a::2, b::2] = q[np.ix_(ys, xs)].mean(axis=(0, 1))
    return out


delta = np.array([r['delta'] for r in history])
load = np.array([r['load'] for r in history]) / P_cr
deflection = np.abs([r['deflection'] for r in history]) / L
stress_unit = P_cr / W                                       # the mean axial stress at the Euler load
limit = np.percentile(np.abs(quarter_pixels(last['fibre'])), 99.5) / stress_unit
x_mid = x0 + W / 2

fig = plt.figure(figsize=(12.8, 7.2))
layout = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.25], hspace=0.38, wspace=0.18, left=0.04, right=0.97, top=0.88,
                          bottom=0.09)
ax_column, ax_load, ax_deflection = (fig.add_subplot(layout[:, 0]), fig.add_subplot(layout[0, 1]),
                                     fig.add_subplot(layout[1, 1]))
ax_load.plot(elastica_delta / L, elastica_load, color=INK, lw=1.8, label="Euler's elastica (exact)")
ax_load.axhline(1.0, color=GREY, lw=1, ls='--')
ax_load.text(delta_max / L, 1.003, 'Euler load P_cr', ha='right', va='bottom', color=GREY, fontsize=9)
ax_deflection.plot(elastica_delta / L, elastica_deflection, color=INK, lw=1.8, label="Euler's elastica (exact)")
path_load, = ax_load.plot([], [], '-', color=BLUE, lw=2, label='muFFTTO: clamped faces, Dirichlet load')
dot_load, = ax_load.plot([], [], 'o', color=BLUE, ms=8, mec='w', mew=1.5)
path_deflection, = ax_deflection.plot([], [], '-', color=BLUE, lw=2, label='muFFTTO')
dot_deflection, = ax_deflection.plot([], [], 'o', color=BLUE, ms=8, mec='w', mew=1.5)
for ax, label in ((ax_load, 'load P / P_cr'), (ax_deflection, 'mid deflection w / L')):
    ax.set_xlim(0, delta_max / L * 1.02)
    ax.set_xlabel('end shortening delta / L')
    ax.set_ylabel(label)
    ax.grid(color=HAIR, lw=0.6)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, loc='lower right', fontsize=9)
ax_load.set_ylim(0, 1.3)
ax_deflection.set_ylim(0, 0.42)
ax_load.set_title('beyond the Euler load the load follows the elastica', fontsize=11)
ax_deflection.set_title('and so does the deflection', fontsize=11)
for side in (-1, 1):
    ax_column.plot([x_mid + side * W / 2] * 2, [y0, y0 + L], color=GREY, lw=0.8, ls='--')
ax_column.set_xlim(x_mid - 0.42 * L, x_mid + 0.42 * L)
ax_column.set_ylim(y0 - 0.12, y0 + L + 0.16)
ax_column.set_aspect('equal')
ax_column.axis('off')
fig.suptitle('Euler buckling of a column clamped at both ends: finite strain, Dirichlet load, the elastica',
             fontsize=14, color=INK)
fig.text(0.5, 0.925, f'L / W = {L / W:.0f}, plane strain, neo-Hooke, Q2 {n_w} x {n_l}, imperfection W / '
         f'{W / imperfection:.0f} in the adapted grid, trust region with a sparse direct solver',
         ha='center', fontsize=9.5, color=GREY)
drawn = []


def draw(frame):
    """the column of load step `frame` and the path so far"""
    step = history[frame]
    for artist in drawn:
        artist.remove()
    drawn.clear()
    nodes = all_nodes(step['current'])
    drawn.append(ax_column.pcolormesh(nodes[0], nodes[1], quarter_pixels(step['fibre']) / stress_unit,
                                      cmap='coolwarm', vmin=-limit, vmax=limit, shading='flat'))
    top = y0 + L - step['delta']
    for y in (y0 - 0.025, top):                                                       # the clamps
        drawn.append(ax_column.add_patch(plt.Rectangle((x_mid - 2.5 * W, y), 5 * W, 0.025, fc='0.25', ec='none')))
    drawn.append(ax_column.annotate('', (x_mid, top + 0.03), (x_mid, top + 0.11),
                                    arrowprops=dict(arrowstyle='-|>', color=ORANGE, lw=2.5, mutation_scale=18)))
    box = dict(fc='w', ec='none', alpha=0.85, pad=1)
    drawn.append(ax_column.text(x_mid + 0.08, top + 0.07, f'u = (0, -{step["delta"] / L:.3f} L)', va='center',
                                color=INK, bbox=box))
    drawn.append(ax_column.text(x_mid + 0.08, y0 - 0.07, 'u = 0', va='center', color=INK, bbox=box))
    path_load.set_data(delta[:frame + 1] / L, load[:frame + 1])
    dot_load.set_data([delta[frame] / L], [load[frame]])
    path_deflection.set_data(delta[:frame + 1] / L, deflection[:frame + 1])
    dot_deflection.set_data([delta[frame] / L], [deflection[frame]])
    return drawn


draw(0)
colorbar = fig.colorbar(drawn[0], ax=ax_column, orientation='horizontal', fraction=0.04, pad=0.01)
colorbar.set_label('stress along the column / (P_cr / W): compression blue, tension red')
folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures',
                      os.path.splitext(os.path.basename(__file__))[0])
os.makedirs(folder, exist_ok=True)
try:                                            # the video needs an ffmpeg (here the one of imageio-ffmpeg)
    import imageio_ffmpeg
    plt.rcParams['animation.ffmpeg_path'] = imageio_ffmpeg.get_ffmpeg_exe()
    frames = list(range(len(history))) + [len(history) - 1] * 18                      # hold the last state
    animation.FuncAnimation(fig, draw, frames=frames).save(
        os.path.join(folder, 'buckling.mp4'), dpi=150,
        writer=animation.FFMpegWriter(fps=12, bitrate=4000, codec='libx264', extra_args=['-pix_fmt', 'yuv420p']))
    print(f'video: {os.path.join(folder, "buckling.mp4")}')
except ImportError:
    print('no video: pip install imageio-ffmpeg')
draw(len(history) - 1)
for frame in np.linspace(0, len(history) - 1, 9).astype(int)[1:-1]:                    # earlier shapes: centre lines
    nodes = all_nodes(history[frame]['current'])
    ax_column.plot(nodes[0][n_w], nodes[1][n_w], color=GREY, lw=0.8, alpha=0.6)
fig.savefig(os.path.join(folder, 'buckling.png'), dpi=150)
print(f'figure: {os.path.join(folder, "buckling.png")}')
