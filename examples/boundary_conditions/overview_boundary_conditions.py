"""
An overview sheet of the boundary conditions: every panel is computed with the library.

Row 1, a body with faces (domain.Domain): the face kinds and the void frame, the fixed dofs of
disc.boundary_constraints(), the nodal forces of disc.boundary_forces() (constant and position-dependent tractions),
mixed periodicity (a layer periodic in x on a clamped substrate).
Row 2, solving: the cantilever against Timoshenko, the 3D box clamped on all faces, the CG iterations of the projected
and the corrected Green under refinement, and why: the largest eigenvalue of the preconditioned operator.
Row 3, faces of adapted grids: forces on a graded and bent face, the patch test on a distorted grid with sliding faces,
Hertz contact by Dirichlet conditions (a rigid cylinder, the contact set by an active set) on a regular and a graded
grid, and the graded grid at the contact.

Run:  python overview_boundary_conditions.py      (serial, about half a minute)

The last panel can show a third-medium Hertz contact study instead (Q2, neo-Hooke, loaded by Dirichlet conditions),
from its saved runs: python overview_boundary_conditions.py DIRICHLET_RUN.npz MEAN_STRAIN_RUN.npz
"""
import os
import sys
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
TMC_RUN, TMC_MEAN_STRAIN = (sys.argv[1:3] + [None, None])[:2]          # optional: the third-medium Hertz study
from muFFTTO import domain, material_models, preconditioners, solvers, visualization_utils  # noqa: E402
from muFFTTO import constraints  # noqa: E402
from muFFTTO.material_data import ScaledMaterial  # noqa: E402
from muFFTTO.tensor_operations import to_host  # noqa: E402

BLUE, ORANGE, INK, GREY, HAIR = '#257de0', '#f47230', '#333333', '#666666', '#e7e7e7'
BODY, VOID = '#c9dbef', '#f4f4f4'
PHASES = ListedColormap(['#f4f4f4', '#b9c9dd', '#b03a2e'])             # third medium, substrate, indenter
plt.rcParams.update({'font.size': 8.5, 'axes.edgecolor': GREY, 'axes.labelcolor': INK, 'xtick.color': GREY,
                     'ytick.color': GREY, 'axes.titlesize': 9.5, 'axes.titlecolor': INK})
t_start = time.time()


def isotropic(dim, E=1.0, poisson=0.3):
    lam, mu = material_models.get_lame_parameters(E=E, poisson=poisson)
    return material_models.get_elastic_tensor_from_lame(dim=dim, lam=lam, mu=mu)


def material_on_body(disc, C, values=None):
    """C (times values [x, y(, z)] if given) on the pixels of the body, void elsewhere."""
    s = disc.get_quad_field_scalar(name='solid')
    s.s[...] = 0.0
    body = disc.body_pixel_mask()
    s.s[..., body] = 1.0 if values is None else values[body]
    return ScaledMaterial([(s, C)]), s


def solve(disc, material, C, bc, forces, preconditioner='corrected', tol=1e-8):
    """Q K Q u = Q f - Q K P(u_D) by CG; returns the field u (with the prescribed values; the next call with this
    discretization overwrites it) and the iterations."""
    def K(x, Kx):
        disc.apply_system_matrix_mugrid(material, x, Kx, formulation='small_strain')

    rhs, u = disc.get_unknown_size_field(name='rhs'), disc.get_unknown_size_field(name='u')
    rhs.s[...] = forces.s
    bc.apply_to_rhs(rhs, K)
    u.s[...] = 0.0
    if preconditioner == 'corrected':
        M = preconditioners.CorrectedGreen(disc, C, bc, formulation='small_strain').apply
    else:
        M = bc.project_preconditioner(preconditioners.Green(disc, C, formulation='small_strain').apply)
    _, info = solvers.conjugate_gradients(disc.communicator, disc.field_collection, bc.project_operator(K), rhs, u,
                                          M, tol=tol, maxiter=5000)
    bc.impose_prescribed_values(u)
    return u, info['iterations']


def body_box(disc):
    x0, y0 = disc.body_origin[:2]
    return x0, x0 + disc.domain.domain_size[0], y0, y0 + disc.domain.domain_size[1]


def draw_grid(ax, disc, values, cmap, x=None, **kw):
    x = visualization_utils.get_grid_coords_two_dim(disc, physical_coordinates=True) if x is None else x
    return ax.pcolormesh(x[0], x[1], values, cmap=cmap, shading='flat', **kw)


def clean(ax, equal=True):
    if equal:
        ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)


def hatch_clamp(ax, x, y0, y1, side=-1, n=8, size=0.035):
    """a clamped face x = const: a thick line with hatching outside"""
    ax.plot([x, x], [y0, y1], color=INK, lw=2.5, solid_capstyle='butt', zorder=5)
    for y in np.linspace(y0, y1, n):
        ax.plot([x, x + side * size], [y, y - size], color=INK, lw=0.8, zorder=5)


def rollers(ax, x0, x1, y, n=7, r=0.018):
    """a sliding face y = const: a line on rollers"""
    ax.plot([x0, x1], [y, y], color=BLUE, lw=2.5, solid_capstyle='butt', zorder=5)
    for x in np.linspace(x0, x1, n):
        ax.add_patch(plt.Circle((x, y - r), r, fc='w', ec=BLUE, lw=0.9, zorder=5))


C2, C3 = isotropic(2), isotropic(3)
fig = plt.figure(figsize=(21, 15.5))
grid = fig.add_gridspec(3, 4, hspace=0.5, wspace=0.18, left=0.03, right=0.985, top=0.9, bottom=0.04)
axes = [[fig.add_subplot(grid[r, c]) for c in range(4)] for r in range(3)]
row_titles = ['B1   a body with faces, computed in a periodic cell: Domain, void frame, clamps and forces',
              'B2-B3   solving: the corrected Green preconditioner '
              '(the exact inverse of the clamped reference problem)',
              'B4   faces of adapted grids: forces over the physical face, Dirichlet contact, the Hertz checks']
for r, text in enumerate(row_titles):
    y = [0.925, 0.605, 0.29][r]
    fig.text(0.03, y, text, fontsize=12, color=INK, fontweight='bold', va='bottom')

# ------------------------------------------------------------------------------------------------- row 1: B1
# 1. face kinds and the void frame
body = domain.Domain([1.0, 0.5], 'elasticity',
                     boundaries={'left': 'clamped', 'bottom': 'sliding', 'right': 'free', 'top': 'free'},
                     void_thickness=0.125)
d1 = domain.Discretization(body, nb_of_pixels_global=(16, 8), element_type='bilinear_rectangle')
ax = axes[0][0]
draw_grid(ax, d1, d1.body_pixel_mask().astype(float), ListedColormap([VOID, BODY]), edgecolors='0.75', lw=0.3)
x0, x1, y0, y1 = body_box(d1)
Lx, Ly = d1.cell.domain_size
ax.plot([0, Lx, Lx, 0, 0], [0, 0, Ly, Ly, 0], color=GREY, lw=1, ls='--')
hatch_clamp(ax, x0, y0, y1)
rollers(ax, x0, x1, y0)
ax.plot([x1, x1], [y0, y1], color=INK, lw=1)
ax.plot([x0, x1], [y1, y1], color=INK, lw=1)
for y in np.linspace(y0 + 0.08, y1 - 0.08, 4):
    ax.annotate('', (x1 + 0.0, y - 0.07), (x1 + 0.0, y), arrowprops=dict(arrowstyle='->', color=ORANGE, lw=1.3))
ax.text(x0 - 0.05, 0.5 * (y0 + y1), "'clamped'", rotation=90, ha='right', va='center', color=INK)
ax.text(0.5 * (x0 + x1), y0 - 0.05, "'sliding'", ha='center', va='top', color=BLUE)
ax.text(x1 + 0.03, 0.5 * (y0 + y1), "'free'\n+ traction", ha='left', va='center', color=INK)
ax.text(0.5 * (x0 + x1), y1 + 0.02, "'free'", ha='center', va='bottom', color=INK)
ax.text(0.5 * (x0 + x1), 0.5 * (y0 + y1), 'body\n16 x 8 pixels', ha='center', va='center', color=INK)
ax.annotate('', (Lx, Ly - 0.06), (x1, Ly - 0.06), arrowprops=dict(arrowstyle='<->', color=GREY, lw=0.8))
ax.text(0.5 * (x1 + Lx), Ly - 0.05, 't', ha='center', va='bottom', color=GREY)
ax.text(Lx, -0.02, 'periodic cell = body + void frame (zero stiffness)', ha='right', va='top', color=GREY, fontsize=8)
ax.set_xlim(-0.12, Lx + 0.02)
ax.set_ylim(-0.12, Ly + 0.03)
clean(ax)
ax.set_title("Domain(boundaries={face: kind}, void_thickness=t)\n"
             "the frame: ceil(t / h) pixels on every non-periodic face")

# 2. the fixed dofs of boundary_constraints
ax = axes[0][1]
draw_grid(ax, d1, d1.body_pixel_mask().astype(float), ListedColormap([VOID, BODY]), edgecolors='0.8', lw=0.3)
bc1 = d1.boundary_constraints()
xn = to_host(d1.get_nodal_points_coordinates().s)[:, 0]
ax.plot(xn[0].ravel(), xn[1].ravel(), '.', color='0.7', ms=2)
for face, marker, color in (('bottom', '^', BLUE), ('left', 's', INK)):
    plane, on_body = d1.face_node_mask(face, through_void=True)[0], d1.face_node_mask(face)[0]
    ax.plot(xn[0][on_body], xn[1][on_body], marker, color=color, ms=5.5, ls='none', zorder=6)
    ax.plot(xn[0][plane & ~on_body], xn[1][plane & ~on_body], marker, mfc='w', mec=color, ms=5.5, ls='none',
            zorder=6)
ax.plot([], [], 's', color=INK, ms=5.5, label="clamped: both components fixed")
ax.plot([], [], '^', color=BLUE, ms=5.5, label="sliding: the normal component fixed")
ax.plot([], [], 's', mfc='w', mec=GREY, ms=5.5, label='open: the same plane in the void frame')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.01), frameon=False, fontsize=8, ncol=1)
clean(ax)
ax.set_title(f'disc.boundary_constraints(): {bc1.nb_constrained_dofs} fixed dofs\n'
             'whole grid planes, through the void (same problem, full planes)')

# 3. the consistent nodal forces of boundary_forces
ax = axes[0][2]
draw_grid(ax, d1, d1.body_pixel_mask().astype(float), ListedColormap([VOID, BODY]), edgecolors='0.8', lw=0.3)
x_c, a_p = x0 + 0.5, 0.3
forces = d1.boundary_forces({'right': [0.0, -1.0],
                             'top': lambda x: [0 * x[0],
                                               -2.0 * np.sqrt(np.clip(1 - ((x[0] - x_c) / a_p) ** 2, 0, None))]})
f = to_host(forces.s)[:, 0]
on = np.abs(f).sum(axis=0) > 0
ax.quiver(xn[0][on], xn[1][on], f[0][on], f[1][on], angles='xy', scale_units='xy', scale=0.9, color=ORANGE,
          width=0.006, zorder=6)
ax.text(x1 + 0.03, y0 + 0.1, 'constant\ntraction:\nhalf the force\nat the edges', ha='left', va='bottom', fontsize=8,
        color=INK)
ax.text(x_c, y1 + 0.02, 'traction t(x) (a pressure bump)', ha='center', va='bottom', fontsize=8, color=INK)
clean(ax)
ax.set_xlim(-0.02, Lx + 0.1)
ax.set_title('disc.boundary_forces({face: t}): f_a = int N_a t dA\nt constant or a function of the position')

# 4. mixed periodicity: the layer on a clamped substrate, periodic in x
layer = domain.Domain([1.0, 0.25], 'elasticity', boundaries={'bottom': 'clamped', 'top': 'free'}, void_thickness=0.0625)
d4 = domain.Discretization(layer, nb_of_pixels_global=(64, 16), element_type='bilinear_rectangle')
Xc = (np.asarray(d4.fft.icoords) + 0.5) * d4.pixel_size[:, None, None] - d4.body_origin[:, None, None]
stiff = np.where(d4.body_pixel_mask(), np.where((Xc[0] - 0.5) ** 2 + (Xc[1] - 0.125) ** 2 < 0.08 ** 2, 10.0, 1.0), 0.0)
mat4, _ = material_on_body(d4, C2, stiff)
u4, _ = solve(d4, mat4, C2, d4.boundary_constraints(), d4.boundary_forces({'top': [1e-3, 0.0]}))
x = visualization_utils.get_grid_coords_two_dim(d4, physical_coordinates=True)
xd = visualization_utils.get_deformed_grid_coords_two_dim(d4, np.zeros((2, 2)), u4, physical_coordinates=True)
ax = axes[0][3]
scale = 0.05 / np.abs(to_host(u4.s)).max()
j0, nb = d4.body_pixel_offset[1], d4.nb_body_pixels[1]
for rows in (slice(0, j0 + 1), slice(j0 + nb, None)):              # the frame rows, undeformed
    ax.pcolormesh(x[0][:, rows], x[1][:, rows], np.zeros((x.shape[1] - 1, x[0][:, rows].shape[1] - 1)),
                  cmap=ListedColormap([VOID]), shading='flat', edgecolors='0.8', lw=0.2)
xb = (x + scale * (xd - x))[:, :, j0:j0 + nb + 1]                     # the body, deformed
ax.pcolormesh(xb[0], xb[1], stiff[:, j0:j0 + nb], cmap=ListedColormap([BODY, BLUE]), shading='flat',
              edgecolors='0.6', lw=0.15)
Lx4, Ly4 = d4.cell.domain_size
ax.plot([0, Lx4, Lx4, 0, 0], [0, 0, Ly4, Ly4, 0], color=GREY, lw=1, ls='--')
b = body_box(d4)
ax.plot([b[0], b[1]], [b[2], b[2]], color=INK, lw=2.5)
ax.text(0.5, -0.015, "'bottom': 'clamped' (frame row below)", ha='center', va='top', color=INK, fontsize=8)
ax.annotate('', (0.75, Ly4 + 0.03), (0.55, Ly4 + 0.03), arrowprops=dict(arrowstyle='->', color=ORANGE, lw=1.3))
ax.text(0.5, Ly4 + 0.045, "'top': 'free', shear traction (frame row above)", ha='center', va='bottom', fontsize=8,
        color=INK)
ax.text(-0.02, 0.5 * Ly4, 'periodic\nin x:\nno frame', ha='right', va='center', color=GREY, fontsize=8)
ax.set_xlim(-0.2, Lx4 + 0.02)
ax.set_ylim(-0.08, Ly4 + 0.12)
clean(ax)
ax.set_title('mixed periodicity: left / right not given = periodic\nthe frame only in y; stiff inclusion (dark)')
print(f'row 1 done ({time.time() - t_start:.0f} s)', flush=True)

# ------------------------------------------------------------------------------------------------- row 2: B2-B3
# 5. the cantilever against Timoshenko
L5, H5, P5, nu5 = 1.0, 0.125, -1e-4, 0.2
beam = domain.Domain([L5, H5], 'elasticity', boundaries={'left': 'clamped', 'bottom': 'free'}, void_thickness=0.0625)
d5 = domain.Discretization(beam, nb_of_pixels_global=(128, 16), element_type='bilinear_rectangle')
C5 = isotropic(2, poisson=nu5)
mat5, s5 = material_on_body(d5, C5)
u5, _ = solve(d5, mat5, C5, d5.boundary_constraints(), d5.boundary_forces({'right': [0.0, P5]}))
right = d5.face_node_mask('right')[0]
tip = to_host(u5.s)[1, 0][right].mean()
lam5, mu5 = material_models.get_lame_parameters(E=1.0, poisson=nu5)
timoshenko = P5 * H5 * L5 ** 3 / (3 * (1 / (1 - nu5 ** 2)) * H5 ** 3 / 12) + P5 * H5 * L5 / (5 / 6 * mu5 * H5)
strain = d5.get_gradient_size_field(name='strain')
d5.apply_gradient_operator_symmetrized_mugrid(u5, strain)
sxx = (np.einsum('ijkl,klq...->ijq...', C5, to_host(strain.s)) * to_host(s5.s)[0])[0, 0].mean(axis=0)
x = visualization_utils.get_grid_coords_two_dim(d5, physical_coordinates=True)
xd = visualization_utils.get_deformed_grid_coords_two_dim(d5, np.zeros((2, 2)), u5, physical_coordinates=True)
scale = 0.15 / np.abs(to_host(u5.s)).max()
ax = axes[1][0]
limit = np.abs(sxx).max()
mesh = ax.pcolormesh(*(x + scale * (xd - x)), np.ma.masked_where(~d5.body_pixel_mask(), sxx), cmap='coolwarm',
                     vmin=-limit, vmax=limit, shading='flat')
b = body_box(d5)
hatch_clamp(ax, b[0], b[2] - 0.01, b[3] + 0.01, size=0.02, n=5)
ax.annotate('', (b[1] + 0.01, b[3] - 0.15), (b[1] + 0.01, b[3] - 0.03),
            arrowprops=dict(arrowstyle='->', color=ORANGE, lw=1.5))
ax.set_anchor('N')
fig.colorbar(mesh, cax=ax.inset_axes([0.1, -0.22, 0.8, 0.06]), orientation='horizontal',
             label='bending stress sigma_xx')
clean(ax)
ax.set_title(f'cantilever (example_2D_cantilever.py), 128 x 16 pixels\n'
             f'tip deflection / Timoshenko = {tip / timoshenko:.4f}; displacement x{scale:.0f}')

# 6. the 3D box clamped on all faces (mid slice)
box = domain.Domain([1.0, 1.0, 1.0], 'elasticity', boundaries={face: 'clamped' for face in domain.Domain.faces(3)},
                    void_thickness=0.125)
d6 = domain.Discretization(box, nb_of_pixels_global=(16, 16, 16), element_type='trilinear_hexahedron')
X6 = (np.asarray(d6.fft.icoords) + 0.5) * d6.pixel_size[:, None, None, None] - d6.body_origin[:, None, None, None]
solid6 = d6.body_pixel_mask() & (np.sum((X6 - 0.5) ** 2, axis=0) > 0.3 ** 2)
mat6, _ = material_on_body(d6, C3, solid6.astype(float))
weight = d6.get_unknown_size_field(name='weight')
weight.s[...] = 0.0
weight.s[1, 0] = -1e-3 * np.prod(d6.pixel_size) * solid6
u6, _ = solve(d6, mat6, C3, d6.boundary_constraints(), weight)
k = d6.nb_of_pixels_global[2] // 2
magnitude = np.linalg.norm(to_host(u6.s)[:, 0, :, :, k], axis=0)                        # nodes of the plane z = k
cells = 0.25 * (magnitude[:-1, :-1] + magnitude[1:, :-1] + magnitude[:-1, 1:] + magnitude[1:, 1:])
xs = np.arange(d6.nb_of_pixels_global[0]) * d6.pixel_size[0]
ax = axes[1][1]
mesh = ax.pcolormesh(xs, xs, np.ma.masked_where(~solid6[:-1, :-1, k].T, cells.T), cmap='Blues', shading='flat')
b6 = d6.body_origin[0]
ax.plot([b6, b6 + 1, b6 + 1, b6, b6], [b6, b6, b6 + 1, b6 + 1, b6], color=INK, lw=2.5)
fig.colorbar(mesh, ax=ax, orientation='horizontal', fraction=0.05, pad=0.02, label='|u| in the middle plane z')
clean(ax)
ax.set_title('3D box with a hole, clamped on all six faces, own weight\n'
             '(example_3D_clamped_box.py; capacitance solve: inner PCG)')

# 7. CG iterations under refinement: projected vs corrected Green
cases = []
for n_h in (8, 16, 32):
    d = domain.Discretization(beam, nb_of_pixels_global=(8 * n_h, n_h), element_type='bilinear_rectangle')
    m, _ = material_on_body(d, C5)
    its = [solve(d, m, C5, d.boundary_constraints(), d.boundary_forces({'right': [0.0, P5]}), p, tol=1e-6)[1]
           for p in ('projected', 'corrected')]
    cases.append(('cantilever 2D', n_h, *its))
for n_h in (8, 16, 32):
    d = domain.Discretization(layer, nb_of_pixels_global=(4 * n_h, n_h), element_type='bilinear_rectangle')
    Xc = (np.asarray(d.fft.icoords) + 0.5) * d.pixel_size[:, None, None] - d.body_origin[:, None, None]
    st = np.where(d.body_pixel_mask(), np.where((Xc[0] - 0.5) ** 2 + (Xc[1] - 0.125) ** 2 < 0.08 ** 2, 10.0, 1.0), 0)
    m, _ = material_on_body(d, C2, st)
    its = [solve(d, m, C2, d.boundary_constraints(), d.boundary_forces({'top': [1e-3, 0.0]}), p, tol=1e-6)[1]
           for p in ('projected', 'corrected')]
    cases.append(('layer, periodic x', n_h, *its))
for n_h in (8, 16, 24):
    d = domain.Discretization(box, nb_of_pixels_global=(n_h,) * 3, element_type='trilinear_hexahedron')
    X = (np.asarray(d.fft.icoords) + 0.5) * d.pixel_size[:, None, None, None] - d.body_origin[:, None, None, None]
    so = d.body_pixel_mask() & (np.sum((X - 0.5) ** 2, axis=0) > 0.3 ** 2)
    m, _ = material_on_body(d, C3, so.astype(float))
    w = d.get_unknown_size_field(name='weight')
    w.s[...] = 0.0
    w.s[1, 0] = -1e-3 * np.prod(d.pixel_size) * so
    its = [solve(d, m, C3, d.boundary_constraints(), w, p, tol=1e-6)[1] for p in ('projected', 'corrected')]
    cases.append(('box 3D, 6 faces', n_h, *its))
print(f'iterations done ({time.time() - t_start:.0f} s): {cases}', flush=True)
ax = axes[1][2]
for name, marker in (('cantilever 2D', 'o'), ('layer, periodic x', 's'), ('box 3D, 6 faces', '^')):
    rows = [c for c in cases if c[0] == name]
    n_h = [r[1] for r in rows]
    ax.plot(n_h, [r[2] for r in rows], marker + '--', color=ORANGE, mfc='w', ms=5, lw=1.2)
    ax.plot(n_h, [r[3] for r in rows], marker + '-', color=BLUE, ms=5, lw=1.5)
    ax.annotate(name, (n_h[-1], rows[-1][2]), xytext=(5, 0), textcoords='offset points', va='center', fontsize=8,
                color=INK)
ax.plot([], [], '-', color=BLUE, lw=1.5, label='corrected Green  (Q K_ref Q)^-1')
ax.plot([], [], '--', color=ORANGE, lw=1.2, label='projected Green  Q G Q')
for name, marker in (('cantilever 2D', 'o'), ('layer, periodic x', 's'), ('box 3D, 6 faces', '^')):
    ax.plot([], [], marker, color=GREY, ms=5, ls='none', label=name)
ax.set_xscale('log', base=2)
ax.set_xticks([8, 16, 24, 32])
ax.set_xticklabels(['8', '16', '24', '32'])
ax.set_xlim(7, 60)
ax.set_ylim(0, None)
ax.set_xlabel('pixels across the body (thickness)')
ax.set_ylabel('CG iterations (relative residual 1e-6)')
ax.grid(color=HAIR, lw=0.6)
ax.spines[['top', 'right']].set_visible(False)
ax.legend(frameon=False, fontsize=8, loc='lower left')
ax.set_title('CG iterations under refinement\ncorrected: flat; projected: grows')

# 8. the largest eigenvalue of the preconditioned operator
ax = axes[1][3]
lams = {'projected': [], 'corrected': []}
sizes = (4, 8, 16, 32)
for n_h in sizes:
    d = domain.Discretization(beam, nb_of_pixels_global=(8 * n_h, n_h), element_type='bilinear_rectangle')
    m, _ = material_on_body(d, C5)
    bc = d.boundary_constraints()

    def K(x_, Kx_, d=d, m=m):
        d.apply_system_matrix_mugrid(m, x_, Kx_, formulation='small_strain')

    A = bc.project_operator(K)
    for name in lams:
        M = (preconditioners.CorrectedGreen(d, C5, bc, formulation='small_strain').apply if name == 'corrected' else
             bc.project_preconditioner(preconditioners.Green(d, C5, formulation='small_strain').apply))
        v, Av, MAv = (d.get_unknown_size_field(name=f'power_{i}') for i in range(3))
        v.s[...] = np.random.default_rng(1).standard_normal(v.s.shape)
        bc.apply_free_node_projection(v)
        for _ in range(80):                                       # power iteration on M Q K Q
            A(v, Av)
            M(Av, MAv)
            lam = np.linalg.norm(MAv.s) / np.linalg.norm(v.s)
            v.s[...] = MAv.s / np.linalg.norm(MAv.s)
        lams[name].append(lam)
ax.plot(sizes, lams['projected'], 'o--', color=ORANGE, mfc='w', ms=5, lw=1.2, label='projected Green')
ax.plot(sizes, lams['corrected'], 'o-', color=BLUE, ms=5, lw=1.5, label='corrected Green')
ax.axhline(1.0, color=INK, lw=1)
ax.text(sizes[-1], 1.25, 'bound 1 for C <= C_ref', ha='right', va='bottom', fontsize=8, color=INK)
ax.set_xscale('log', base=2)
ax.set_xticks(sizes)
ax.set_xticklabels([str(s_) for s_ in sizes])
ax.set_ylim(0, max(lams['projected']) * 1.1)
ax.set_xlabel('pixels across the cantilever')
ax.set_ylabel('largest eigenvalue of M Q K Q')
ax.grid(color=HAIR, lw=0.6)
ax.spines[['top', 'right']].set_visible(False)
ax.legend(frameon=False, fontsize=8, loc='upper left')
ax.set_title('why: the largest eigenvalue (power iteration)\nprojected grows like 1/h; corrected stays at most 1')
print(f'row 2 done ({time.time() - t_start:.0f} s)', flush=True)

# ------------------------------------------------------------------------------------------------- row 3: B4
# 9. forces on a moved face: graded along the face and bent
plate = domain.Domain([1.0, 0.5], 'elasticity', boundaries={'bottom': 'clamped', 'top': 'free'}, void_thickness=0.125)
d9 = domain.Discretization(plate, nb_of_pixels_global=(16, 8), element_type='bilinear_rectangle', grid='adapted')
X = d9.grid.regular_vertex_coordinates()
x = X.copy()
x[0] = X[0] - 0.7 / (2 * np.pi) * np.sin(2 * np.pi * (X[0] - 0.5))                      # graded towards x = 0.5
top9, end9 = d9.body_origin[1] + 0.5, d9.cell.domain_size[1]
ramp = np.where(X[1] > top9 - 1e-9, (end9 - X[1]) / (end9 - top9), 0.0)
x[1] = X[1] + ramp * 0.25 * (x[0] - 0.5) ** 2                                              # the top face bent
d9.grid.set_grid_deformation(x)
f9 = to_host(d9.boundary_forces({'top': [0.0, -1.0]}).s)[:, 0]
xn9 = to_host(d9.get_nodal_points_coordinates().s)[:, 0]
ax = axes[2][0]
draw_grid(ax, d9, d9.body_pixel_mask().astype(float), ListedColormap([VOID, BODY]), edgecolors='0.6', lw=0.3)
on = np.abs(f9).sum(axis=0) > 0
ax.quiver(xn9[0][on], xn9[1][on], f9[0][on], f9[1][on], angles='xy', scale_units='xy', scale=0.8, color=ORANGE,
          width=0.006, zorder=6)
face, _, _ = constraints.face_nodes(d9, 'top')
ax.plot(face[0], face[1], color=INK, lw=1.2)
clean(ax)
ax.set_title('constant pressure on a graded and bent face\nforce = pressure x the physical length of the segments')

# 10. patch test on a distorted grid with sliding faces
block = domain.Domain([1.0, 0.6], 'elasticity', boundaries={'left': 'sliding', 'bottom': 'sliding'}, void_thickness=0.2)
d10 = domain.Discretization(block, nb_of_pixels_global=(10, 6), element_type='bilinear_rectangle', grid='adapted')
X = d10.grid.regular_vertex_coordinates()
size = np.reshape(block.domain_size, (2, 1, 1))
sb = np.clip((X - np.reshape(d10.body_origin, (2, 1, 1))) / size, 0, 1)
x = X.copy()
for axis in range(2):
    x[axis] += 0.25 * size[axis, 0] / np.pi * np.sin(np.pi * sb[axis]) * (1 + 0.5 * np.cos(np.pi * sb[1 - axis]))
d10.grid.set_grid_deformation(x)
t10 = 0.08
mat10, _ = material_on_body(d10, C2)
u10, _ = solve(d10, mat10, C2, d10.boundary_constraints(), d10.boundary_forces({'right': [t10, 0.0]}), tol=1e-11)
strain = d10.get_gradient_size_field(name='strain')
d10.apply_gradient_operator_symmetrized_mugrid(u10, strain)
stress = np.einsum('ijkl,klq...->ijq...', C2, to_host(strain.s))[..., d10.body_pixel_mask()]
exact = np.zeros((2, 2, 1, 1))
exact[0, 0] = t10
deviation = np.abs(stress - exact).max() / t10
x = visualization_utils.get_grid_coords_two_dim(d10, physical_coordinates=True)
xd = visualization_utils.get_deformed_grid_coords_two_dim(d10, np.zeros((2, 2)), u10, physical_coordinates=True)
ax = axes[2][1]
i0, j0 = d10.body_pixel_offset
ni, nj = d10.nb_body_pixels
cells = (slice(None), slice(i0, i0 + ni + 1), slice(j0, j0 + nj + 1))       # the corners of the body pixels
ax.pcolormesh(x[cells][0], x[cells][1], np.ones((ni, nj)), cmap=ListedColormap([HAIR]), shading='flat',
              edgecolors='0.6', lw=0.5)
scale = 0.25 / np.abs(to_host(u10.s)).max()
xd = (x + scale * (xd - x))[cells]
ax.pcolormesh(xd[0], xd[1], np.ones((ni, nj)), cmap=ListedColormap([BODY]), shading='flat', edgecolors=BLUE,
              lw=0.6, alpha=0.8)
ax.text(0.5 * (x[cells][0].min() + x[cells][0].max()), x[cells][1].min() - 0.07,
        'grey: the distorted grid; blue: deformed (x' + f'{scale:.0f})', ha='center', va='top', fontsize=8,
        color=INK)
b = body_box(d10)
rollers(ax, b[0], b[1], b[2], n=8, r=0.02)
ax.plot([b[0], b[0]], [b[2], b[3]], color=BLUE, lw=2.5)
right_edge = xd[0].max()
ax.annotate('', (right_edge + 0.22, 0.5 * (b[2] + b[3])), (right_edge + 0.03, 0.5 * (b[2] + b[3])),
            arrowprops=dict(arrowstyle='->', color=ORANGE, lw=1.5))
ax.set_xlim(b[0] - 0.1, right_edge + 0.3)
ax.set_ylim(b[2] - 0.2, b[3] + 0.05)
clean(ax)
ax.set_title(f'patch test on a distorted grid, faces sliding / pulled\n'
             f'the deformed body stays a rectangle: |sigma - t e_x e_x| / t <= {deviation:.0e}')

# 11. Hertz contact by Dirichlet conditions (rigid cylinder) on the regular and the graded grid
R11, delta11, E_star = 1.0, 0.004, 1.0 / (1 - 0.3 ** 2)
layer11 = domain.Domain([1.0, 0.5], 'elasticity', boundaries={'bottom': 'clamped', 'top': 'free'},
                        void_thickness=1 / 16)


def hertz_contact(grid_kind, n=128):
    d = domain.Discretization(layer11, nb_of_pixels_global=(n, n // 2), element_type='bilinear_rectangle',
                              grid=grid_kind)
    if grid_kind == 'adapted':
        X_ = d.grid.regular_vertex_coordinates()
        x_ = X_.copy()
        x_[0] = X_[0] - 0.9 / (2 * np.pi) * np.sin(2 * np.pi * (X_[0] - 0.5))
        s_ = (X_[1] - d.body_origin[1]) / 0.5
        x_[1] = np.where((s_ >= 0) & (s_ <= 1), d.body_origin[1] + 0.5 * np.tanh(2 * s_) / np.tanh(2.0), X_[1])
        d.grid.set_grid_deformation(x_)
    m, _ = material_on_body(d, C2)

    def K(v, Kv):
        d.apply_system_matrix_mugrid(m, v, Kv, formulation='small_strain')

    bottom = d.face_node_mask('bottom', through_void=True)
    face_, on_top, place = constraints.face_nodes(d, 'top')
    segment = np.linalg.norm(np.diff(face_, axis=1), axis=0)
    share = (0.5 * (segment + np.roll(segment, 1)))[place]
    xs_ = to_host(d.get_nodal_points_coordinates().s)[0, 0][on_top]
    cylinder = -delta11 + (xs_ - 0.5) ** 2 / (2 * R11)
    contact = cylinder < 0
    for _ in range(30):
        mask = np.zeros(d.unknown_size, dtype=bool)
        values = np.zeros(d.unknown_size)
        mask[:, bottom] = True
        mask[1, 0][on_top] = contact
        values[1, 0][on_top] = np.where(contact, cylinder, 0.0)
        bc_ = constraints.NodalConstraints.from_mask(d, constrained_mask=mask, prescribed_values=values)
        no_forces = d.get_unknown_size_field(name='no_forces')
        no_forces.s[...] = 0.0
        u_, _ = solve(d, m, C2, bc_, no_forces, tol=1e-9)
        Ku = d.get_unknown_size_field(name='Ku')
        K(u_, Ku)
        reaction = to_host(Ku.s)[1, 0][on_top]
        release = contact & (reaction > 0)
        penetrate = ~contact & (to_host(u_.s)[1, 0][on_top] > cylinder + 1e-12)
        if not release.any() and not penetrate.any():
            break
        contact = (contact & ~release) | penetrate
    pressure = np.where(contact, -reaction / share, 0.0)
    P = np.sum(pressure * share)
    a_h = np.sqrt(4 * P * R11 / (np.pi * E_star))
    strain_ = d.get_gradient_size_field(name='strain')
    d.apply_gradient_operator_symmetrized_mugrid(u_, strain_)
    syy = np.einsum('ijkl,klq...->ijq...', C2, to_host(strain_.s))[1, 1].mean(axis=0)
    state = dict(disc=d, u=u_, syy=syy, on_top=on_top, contact=contact)
    return xs_, pressure, a_h, 2 * P / (np.pi * a_h), int(contact.sum()), state


ax = axes[2][2]
xi = np.linspace(-1.3, 1.3, 400)
ax.plot(xi, np.sqrt(np.clip(1 - xi ** 2, 0, None)), color=INK, lw=1.5, label='Hertz')
for kind, color, fill in (('regular', ORANGE, 'w'), ('adapted', BLUE, BLUE)):
    xs_, pressure, a_h, p0_h, nodes, graded = hertz_contact(kind)
    near = np.abs(xs_ - 0.5) < 1.3 * a_h
    ax.plot((xs_[near] - 0.5) / a_h, pressure[near] / p0_h, 'o', ms=4, mfc=fill, mec=color,
            label=f'{"graded" if kind == "adapted" else "regular"} grid 128 x 64: {nodes} nodes in contact')
ax.set_xlabel('x / a_Hertz')
ax.set_ylabel('contact pressure / p0_Hertz')
ax.grid(color=HAIR, lw=0.6)
ax.spines[['top', 'right']].set_visible(False)
ax.legend(frameon=False, fontsize=7.5, loc='lower center')
ax.set_title('Hertz contact by Dirichlet conditions (rigid cylinder)\n'
             'contact nodes: u_y prescribed, set found by an active set')

# 12. the third-medium Hertz study loaded by Dirichlet conditions (if given), else the graded grid at the contact
ax = axes[2][3]
if TMC_RUN:
    run = dict(np.load(TMC_RUN))
    n12, J0, L12 = int(run['n']), int(run['J0']), float(run['L'])
    pos = run['pos'][-1][:, :, J0:J0 + n12 + 1]
    q = np.concatenate([pos, pos[:, :1] + np.array([L12, 0.0])[:, None, None]], axis=1)
    ax.pcolormesh(q[0], q[1], run['phase'][:, J0:J0 + n12], cmap=PHASES, vmin=-0.5, vmax=2.5, edgecolors='0.6', lw=0.08)
    yb, yt = q[1][:, 0].mean(), q[1][:, -1].mean()
    ax.plot([0, L12], [yb, yb], color=INK, lw=2.5)
    ax.plot([0, L12], [yt, yt], color=INK, lw=2.5)
    for xa in (0.2, 0.5, 0.8):
        ax.annotate('', (xa, yt - 0.005), (xa, yt + 0.09), arrowprops=dict(arrowstyle='->', color=ORANGE, lw=1.3))
    ax.text(0.0, yt + 0.1, f'top clamped, moved down: u = (0, -{run["delta"][-1]:.3f})', ha='left', va='bottom',
            fontsize=8, color=INK)
    ax.text(0.5, yb - 0.02, 'bottom clamped: u = 0', ha='center', va='top', fontsize=8, color=INK)
    inset = ax.inset_axes([0.53, 0.2, 0.47, 0.6])
    a12 = float(run['a_H'][-1])
    inset.pcolormesh(q[0], q[1], run['phase'][:, J0:J0 + n12], cmap=PHASES, vmin=-0.5, vmax=2.5, edgecolors='0.35',
                     lw=0.2)
    surface_row = round(float(run['H']) / float(run['h']))
    yc = np.interp(0.5, q[0][:, surface_row], q[1][:, surface_row])
    inset.set_xlim(0.5 - 2.5 * a12, 0.5 + 2.5 * a12)
    inset.set_ylim(yc - 1.2 * a12, yc + 0.8 * a12)
    inset.set_xticks([])
    inset.set_yticks([])
    inset.set_aspect('equal')
    inset.set_title('the contact zone', fontsize=8, color=INK)
    window = (0.5 - 2.5 * a12, yc - 1.2 * a12, 5 * a12, 2 * a12)
    ax.add_patch(plt.Rectangle(window[:2], window[2], window[3], fill=False, ec=INK, lw=1, zorder=7))
    ax.set_xlim(-0.02, 2.0)
    ax.set_ylim(yb - 0.08, yt + 0.16)
    clean(ax)
    mean_strain = dict(np.load(TMC_MEAN_STRAIN))
    ax.set_title(f'third-medium Hertz study (Q2, n = {n12}), Dirichlet load\n'
                 f'a/a_H {run["a_mom"][-1] / a12:.3f}, p0/p0_H {run["p_max"][-1] / run["p0_H"][-1]:.3f}  '
                 f'(mean strain: {mean_strain["a_mom"][-1] / mean_strain["a_H"][-1]:.3f}, '
                 f'{mean_strain["p_max"][-1] / mean_strain["p0_H"][-1]:.3f})')

else:
    d, u_, syy = graded['disc'], graded['u'], graded['syy']
    x = visualization_utils.get_grid_coords_two_dim(d, physical_coordinates=True)
    xd = visualization_utils.get_deformed_grid_coords_two_dim(d, np.zeros((2, 2)), u_, physical_coordinates=True)
    exaggeration = 5.0
    xe = x + exaggeration * (xd - x)
    body12 = d.body_pixel_mask()
    limit = np.abs(syy[body12]).max()
    j0, nb = d.body_pixel_offset[1], d.nb_body_pixels[1]
    xb = xe[:, :, j0:j0 + nb + 1]                                     # the corners of the body pixels
    mesh = ax.pcolormesh(xb[0], xb[1], syy[:, j0:j0 + nb], cmap='coolwarm', vmin=-limit, vmax=limit, shading='flat')
    for line in range(0, xb.shape[1], 3):                             # every third grid line: the grading
        ax.plot(xb[0][line], xb[1][line], color='0.35', lw=0.3)
    for line in range(0, xb.shape[2], 3):
        ax.plot(xb[0][:, line], xb[1][:, line], color='0.35', lw=0.3)
    xn12 = to_host(d.get_nodal_points_coordinates().s)[:, 0]
    un12 = to_host(u_.s)[:, 0]
    top_x = (xn12[0] + exaggeration * un12[0])[graded['on_top']]
    top_y = (xn12[1] + exaggeration * un12[1])[graded['on_top']]
    ax.plot(top_x[graded['contact']], top_y[graded['contact']], 'o', color=INK, ms=2.5, zorder=6)
    surface = d.body_origin[1] + 0.5
    xi12 = np.linspace(0.5 - 2.5 * a_h, 0.5 + 2.5 * a_h, 200)
    ax.plot(xi12, surface + exaggeration * (-delta11 + (xi12 - 0.5) ** 2 / (2 * R11)), color=INK, lw=1.5)
    ax.set_xlim(0.5 - 2.5 * a_h, 0.5 + 2.5 * a_h)
    ax.set_ylim(surface - 2.2 * a_h, surface + 0.6 * a_h)
    fig.colorbar(mesh, cax=ax.inset_axes([0.1, -0.1, 0.8, 0.04]), orientation='horizontal', label='sigma_yy')
    clean(ax)
    ax.set_title(f'the graded grid at the contact, displacement x{exaggeration:.0f}\n'
                 'dots: the nodes in contact; line: the cylinder')

fig.suptitle('Boundary conditions in muFFTTO: every panel computed with the library',
             fontsize=14, color=INK, y=0.985)
folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures',
                      os.path.splitext(os.path.basename(__file__))[0])
os.makedirs(folder, exist_ok=True)
out = os.path.join(folder, 'overview_boundary_conditions.png')
fig.savefig(out, dpi=130)
print(f'figure {out} ({time.time() - t_start:.0f} s)')
