"""Hertz contact simulated with the third medium (TMC), compared with the analytical solution (Martin, ml).

What is simulated
-----------------
A periodic cell L x L (all lengths in units of L, stresses in units of the shear modulus mu of the substrate), from
bottom to top:
    substrate (0 <= y <= H) | gap of third medium (thickness --gap at the tip) | stiff indenter, 0.3 L thick at the
    tip and bonded to the substrate of the cell above (periodicity).
The lower surface of the indenter (--shape):
    'arc'  : one circular arc of radius R over the whole cell width (needs R > L/2; default R = L),
    'ball' : a circle of radius R near the tip (|x - L/2| <= R/2), then a smooth blend to a flat surface (R <= L/2).
Load: mean compression only, F_yy = 1 - eps and <P_xx> = 0 (F_xx is an unknown). First the gap closes
(eps = gap / L), then the indenter is pushed into the substrate. Load per unit length P = |<P_yy>| L.

What is compared with Hertz (hertz_contact_2D_analytical_ml.py, same folder)
-----------------------------------------------------------------------------
In every load step, at the same load P:
    a_H, p0_H     Hertz half-width and peak pressure, a = sqrt(4 P R / (pi E*)), p0 = 2 P / (pi a)
    a_mom         simulated half-width from the moments of the pressure profile, a = 2 sqrt(<x^2>) (exact for
                  the Hertz ellipse)
    p_max         simulated peak pressure
    e_prof        relative L2 error of the whole pressure profile, || p - p_Hertz || / || p_Hertz ||
    p_out         largest pressure outside the Hertz contact (|x| > 1.25 a_H) / p0_H: load carried by the third
                  medium where Hertz has a gap
The pressure is -sigma_yy (Cauchy) at the top row of quadrature points of the top substrate elements (Gauss: 0.11 h
below the surface, Lobatto: on the surface). The run stops when a_H > --a_max (default L/16).
Output (folder --out): hertz_tmc.npz (all steps), summary.json (parameters + the comparison at the last step),
hertz_tmc.png (figure). hertz_contact_2D_parametric_study_ml.py runs this script for a list of parameter values.

Hertz assumes a half-space, small strains, a << R and frictionless contact. The parameters below change how well
the simulation meets these assumptions (contact size, cell, substrate thickness) and how well TMC models a contact
(third-medium stiffness, regularization, gap, grid, element quadrature, resolution).

The grid
--------
'mapped' (default): a smooth map of the regular grid, x' = x, y' = y + s(x) psi(y) (s = height of the indenter surface
above its tip, psi = 0 in the substrate, 0 -> 1 across the gap rows, 1 -> 0 from the tip to the top of the cell). The
row above the gap lands exactly on the indenter surface: no pixel staircase. Integrals are pulled back to the regular
grid with F_g and J_g (functions pull / push), as in TR_SRI_..._ml_adapted_grid.py.
'pixel': the regular grid, every pixel takes the phase of its centre (staircase surface). The tip of the indenter is
then a flat facet about sqrt(8 R h) wide, and the contact behaves like a flat punch until it is much wider than that.

Method: Q2 elements (3 x 3 Gauss or Gauss-Lobatto quadrature), neo-Hooke, TMC with the HuHu-LuLu regularization in
the third medium (k_r = alpha L^2 mu), trust region with exact subproblems (sparse direct solver), the lateral stretch
as a bordered unknown, solid-phase start point of every load step.

Run:  python hertz_contact_2D_TMC_ml.py -n 64                 (about a minute)
      python hertz_contact_2D_TMC_ml.py -n 64 --grid pixel
      python hertz_contact_2D_TMC_ml.py -h                    (all parameters)
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.abspath(os.path.join(HERE, '..', '..'))]       # this folder, the muFFTTO root

from muFFTTO import domain, direct_solvers, solvers_nonlinear, sparse_assembly
import hertz_contact_2D_analytical_ml as hz

parser = argparse.ArgumentParser(description='Hertz contact with third medium contact (periodic cell, mean strain) '
                                             'compared with the analytical solution',
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
g = parser.add_argument_group('discretization')
g.add_argument('-n', type=int, default=64, help='elements per side of the cell (multiple of 4)')
g.add_argument('--grid', choices=['mapped', 'pixel'], default='mapped',
               help="'mapped': rows follow the indenter surface; 'pixel': regular grid, phase of the pixel centre")
g.add_argument('--quad', choices=['gauss', 'lobatto'], default='gauss',
               help='3 x 3 quadrature of the Q2 elements: Gauss-Legendre or Gauss-Lobatto (points at the nodes)')
g = parser.add_argument_group('geometry (units of L)')
g.add_argument('--shape', choices=['arc', 'ball'], default='arc',
               help="'arc': one circular arc over the whole width; 'ball': circle near the tip, then flat")
g.add_argument('--R', type=float, default=None, help="indenter radius (default 1 for 'arc', 0.25 for 'ball')")
g.add_argument('--gap', type=float, default=1 / 16, help='initial gap at the tip (rounded to whole rows, >= 1 row)')
g = parser.add_argument_group('materials (units of mu of the substrate)')
g.add_argument('--nu', type=float, default=0.3, help='Poisson ratio of substrate and indenter')
g.add_argument('--indenter_mu', type=float, default=1000.0, help='shear modulus of the indenter')
g.add_argument('--tm_mu', type=float, default=1e-6, help='shear modulus of the third medium')
g.add_argument('--tm_lam', type=float, default=1.5, help='lambda / mu of the third medium')
g.add_argument('--alpha', type=float, default=1e-6, help='regularization k_r = alpha L^2 mu in the third medium')
g = parser.add_argument_group('loading and output')
g.add_argument('--a_max', type=float, default=1 / 16, help='stop when the Hertz half-width a(P) > a_max')
g.add_argument('-inc', type=int, default=40, help='load steps from just before contact to (about) a_max')
g.add_argument('--eps_max', type=float, default=None, help='stop at this mean compression at the latest')
g.add_argument('--out', default=None, help='output folder (default hertz_tmc_<shape>_<grid>_<quad>_n<n>)')
g.add_argument('--no_plot', action='store_true', help='no figure at the end')
args = parser.parse_args()

# ---- geometry ----------------------------------------------------------------------------------------------------------
n = args.n
L = 1.0
R = args.R if args.R is not None else (1.0 if args.shape == 'arc' else 0.25)
h = L / n
GAP_ROWS = max(1, round(args.gap / h))
G0 = GAP_ROWS * h                                  # initial gap at the tip (whole rows)
Y_TIP = round(0.7 * L / h) * h                     # tip of the indenter (a grid row): 0.3 L of indenter above it
H = Y_TIP - G0                                     # substrate thickness
assert n % 4 == 0, 'n must be a multiple of 4'
if args.shape == 'arc':
    assert R > 0.5 * L, "--shape arc needs R > L/2 (the arc spans the whole cell width)"
else:
    assert R <= 0.5 * L, "--shape ball needs R <= L/2 (circle up to R/2 from the tip, flat beyond R)"
    X1, X2 = 0.5 * R, 1.0 * R                      # circle for |x - L/2| <= X1, flat for >= X2
    S1, D1 = R - np.sqrt(R ** 2 - X1 ** 2), X1 / np.sqrt(R ** 2 - X1 ** 2)
    S2 = S1 + 0.5 * D1 * (X2 - X1)


def surface_height(x):
    """height s(x) of the indenter surface above its tip (periodic in x)"""
    u = np.abs(np.mod(x, L) - L / 2)
    circle = R - np.sqrt(np.clip(R ** 2 - u ** 2, 0, None))
    if args.shape == 'arc':
        return circle
    blend = S1 + D1 * (u - X1) - 0.5 * D1 * (u - X1) ** 2 / (X2 - X1)       # slope D1 -> 0, C1 at X1 and X2
    return np.where(u <= X1, circle, np.where(u <= X2, blend, S2))


def psi(y):
    """0 in the substrate, 0 -> 1 across the gap, 1 -> 0 from the tip to the top of the cell"""
    return np.where(y <= H, 0.0, np.where(y <= Y_TIP, (y - H) / G0, (L - y) / (L - Y_TIP)))


# ---- materials ---------------------------------------------------------------------------------------------------------
lam_over_mu = 2 * args.nu / (1 - 2 * args.nu)      # plane strain: nu = lambda / (2 (lambda + mu))
MU = {0: args.tm_mu, 1: 1.0, 2: args.indenter_mu}  # 0 third medium, 1 substrate, 2 indenter
LAM = {0: args.tm_lam * args.tm_mu, 1: lam_over_mu * MU[1], 2: lam_over_mu * MU[2]}
Es = hz.e_star(MU[1], LAM[1], MU[2], LAM[2])       # Hertz effective modulus of the two bodies
out = args.out or f'hertz_tmc_{args.shape}_{args.grid}_{args.quad}_n{n}'
os.makedirs(out, exist_ok=True)
print(f'cell L x L, {args.shape} R = {R:g} L, n = {n} (h = L/{n}), {args.grid} grid, {args.quad} quadrature | '
      f'gap {GAP_ROWS} rows = {G0:.4f} L, substrate H = {H:.3f} L | nu {args.nu}, indenter mu {args.indenter_mu:g}, '
      f'E* = {Es:.4f} mu | third medium mu {args.tm_mu:g}, lambda/mu {args.tm_lam:g}, alpha {args.alpha:g}')

# ---- discretization and the grid ---------------------------------------------------------------------------------------
cell = domain.PeriodicUnitCell(domain_size=[L, L], problem_type='elasticity')
disc = domain.Discretization(cell=cell, nb_of_pixels_global=(n, n), discretization_type='finite_element',
                             element_type='biquadratic_rectangle' + ('_lobatto' if args.quad == 'lobatto' else ''))
rows = np.broadcast_to(np.arange(n)[None, :], (n, n))
Xn = np.asarray(disc.get_nodal_points_coordinates().s)                            # [dim, node, x, y] regular grid
grid_disp = disc.get_unknown_size_field(name='grid_disp')
grid_disp.s[0] = 0.0
if args.grid == 'mapped':
    phase = np.where(rows < round(H / h), 1, np.where(rows < round(Y_TIP / h), 0, 2))   # 0 TM, 1 substrate, 2 indenter
    grid_disp.s[1] = surface_height(Xn[0]) * psi(Xn[1])                          # exact at every Q2 node
else:                                          # regular grid: the indenter is the pixels whose centre is above its surface
    xc_, yc_ = (np.arange(n)[:, None] + 0.5) * h, (np.arange(n)[None, :] + 0.5) * h
    phase = np.where(rows < round(H / h), 1, np.where(yc_ >= Y_TIP + surface_height(xc_), 2, 0))
    grid_disp.s[1] = 0.0
    print(f'pixel grid: the tip is a flat facet of {int((phase[:, round(Y_TIP / h)] == 2).sum())} pixels')
Fg_field = disc.get_displacement_gradient_sized_field(name='Fg')
disc.fft.communicate_ghosts(grid_disp)
disc.apply_gradient_operator_mugrid(u_inxyz=grid_disp, grad_u_ijqxyz=Fg_field)
Fg = np.asarray(Fg_field.s).copy() + np.eye(2)[:, :, None, None, None]
Jg = Fg[0, 0] * Fg[1, 1] - Fg[0, 1] * Fg[1, 0]
assert Jg.min() > 0.1, f'grid map too distorted (min J_g = {Jg.min():.3f}): the indenter surface rises too much'
Fg_inv = np.stack([np.stack([Fg[1, 1], -Fg[0, 1]]), np.stack([-Fg[1, 0], Fg[0, 0]])]) / Jg
Xref = Xn + np.asarray(grid_disp.s)                                               # reference positions of the nodes
print(f'grid map: J_g in [{Jg.min():.3f}, {Jg.max():.2f}]')


def pull(G):      # physical gradient from the grid gradient
    return np.einsum('ik...,kj...->ij...', G, Fg_inv)


def push(P):      # what B^T W acts on for a physical stress P
    return Jg * np.einsum('ij...,kj...->ik...', P, Fg_inv)


# ---- fields, material ------------------------------------------------------------------------------------------------
w_q = np.asarray(disc.quadrature_weights)
mu = np.broadcast_to(np.choose(phase, [MU[0], MU[1], MU[2]]), (len(w_q), n, n))   # [q, x, y]
lam = np.broadcast_to(np.choose(phase, [LAM[0], LAM[1], LAM[2]]), (len(w_q), n, n))
u_f = disc.get_unknown_size_field(name='u')
g_f = disc.get_displacement_gradient_sized_field(name='grad_u')
p_f = disc.get_displacement_gradient_sized_field(name='push')
r_f = disc.get_unknown_size_field(name='r')
state = {}


def inv_T(M):
    return np.stack([np.stack([M[1, 1], -M[1, 0]]), np.stack([-M[0, 1], M[0, 0]])]) / (M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0])


def material(F):
    """neo-Hooke: W = mu/2 (F:F - 2) - mu ln J + lam/2 (ln J)^2, P = mu (F - F^-T) + lam ln J F^-T"""
    J = F[0, 0] * F[1, 1] - F[0, 1] * F[1, 0]
    if J.min() <= 0:
        raise RuntimeError('inverted element')
    FiT, lnJ = inv_T(F), np.log(J)
    state.update(F=F, FiT=FiT, lnJ=lnJ, J=J)
    return mu * (F - FiT) + lam * lnJ * FiT, 0.5 * mu * (np.einsum('ij...,ij...->...', F, F) - 2) - mu * lnJ + 0.5 * lam * lnJ ** 2


def dP(dF):
    FiT, lnJ = state['FiT'], state['lnJ']
    ABC = np.einsum('ik...,lk...,lj...->ij...', FiT, dF, FiT)                    # F^-T dF^T F^-T
    return mu * (dF + ABC) + lam * (np.einsum('ij...,ij...->...', FiT, dF) * FiT - lnJ * ABC)


def BT(P_phys):
    """B^T W push(P): nodal forces of a physical stress field"""
    p_f.s[...] = push(P_phys)
    disc.fft.communicate_ghosts(p_f)
    disc.apply_gradient_transposed_operator_mugrid(gradient_field_ijqxyz=p_f, div_u_fnxyz=r_f, apply_weights=True)
    return np.asarray(r_f.s).ravel().copy()


def grad(u_flat):
    u_f.s[...] = u_flat.reshape(u_f.s.shape)
    disc.fft.communicate_ghosts(u_f)
    disc.apply_gradient_operator_mugrid(u_inxyz=u_f, grad_u_ijqxyz=g_f)
    return pull(np.asarray(g_f.s))


# ---- third-medium regularization (constant matrix, third medium only) -------------------------------------------------
# R = k_r (H u : H u - (L u . L u) / 2), H = Hessian, L = Laplacian (Frederiksen et al. 2025), on the regular grid
assembly = sparse_assembly.SparseAssembly(disc)
k_r = args.alpha * L ** 2 * MU[1]
hess_u = disc.get_displacement_hessian_size_field(name='reg_hess_u')
lap_u = disc.get_displacement_laplacian_at_quad_field(name='reg_lap_u')
reg_x = disc.get_unknown_size_field(name='reg_x')
H_a, L_a = [], []
for c_, node_, offset_ in assembly.element_unknowns:
    reg_x.s[...] = 0.0
    reg_x.s[(c_, node_) + offset_] = 1.0
    disc.fft.communicate_ghosts(reg_x)
    disc.apply_hessian_operator_to_vector_field_mugrid(u_inxyz=reg_x, hess_u_ijkqxyz=hess_u)
    H_a.append(np.array(hess_u.s[(Ellipsis, 0, 0)]))
    disc.laplacian.apply(nodal_field=reg_x, quadrature_point_field=lap_u)
    L_a.append(np.array(lap_u.s[(Ellipsis, 0, 0)]))
H_a, L_a = np.array(H_a), np.array(L_a)
R_e = k_r * (np.einsum('bijkq,aijkq,q->ba', H_a, H_a, w_q) - np.einsum('bilq,ailq,q->ba', L_a, L_a, w_q) / 2)
R_reg = assembly.pattern.copy()
R_reg.data = np.bincount(assembly.position, weights=(R_e[:, :, None, None] * (phase == 0)).ravel(),
                         minlength=assembly.pattern.nnz)

# ---- unknowns x = (u, f): u fluctuation, f = F_xx - 1 (scaled); <P_xx> = 0 from stationarity in f ----------------------
nb_u = u_f.s.size
F_SCALE = 1.0 / n ** 2
fix_px = (n // 2, round(H / h) // 2)                                                # pinned node: inside the substrate
fixed = np.ravel_multi_index(([0, 1], [0, 0], [fix_px[0]] * 2, [fix_px[1]] * 2), u_f.s.shape)
direct = direct_solvers.symmetric_solver('auto')
F_mac = np.eye(2)
INADMISSIBLE = 1e30


def evaluate(x):
    Fm = F_mac.copy()
    Fm[0, 0] = 1.0 + F_SCALE * x[nb_u]
    F = grad(x[:nb_u]) + Fm[:, :, None, None, None]
    P, W = material(F)
    return Fm, F, P, W


def fun(x):
    try:
        Fm, F, P, W = evaluate(x)
    except RuntimeError:
        return INADMISSIBLE, np.zeros_like(x)
    Ru = R_reg @ x[:nb_u]
    energy = float((W * Jg * w_q[:, None, None]).sum()) + 0.5 * float(x[:nb_u] @ Ru)
    g_f_ = float((P[0, 0] * Jg * w_q[:, None, None]).sum()) * F_SCALE
    return energy, np.concatenate([BT(P) + Ru, [g_f_]])


def hess(x):
    evaluate(x)
    Huu = assembly.assemble(lambda dG: push(dP(pull(dG)))) + R_reg
    e = np.zeros((2, 2, 1, 1, 1)); e[0, 0] = F_SCALE                                # dF of the unknown f
    dPf = dP(np.broadcast_to(e, state['F'].shape))
    col = np.concatenate([BT(dPf), [float((dPf[0, 0] * Jg * w_q[:, None, None]).sum()) * F_SCALE]])
    return sparse_assembly.bordered(Huu, col)


def mean_P(P):
    return np.einsum('ijqxy,qxy,q->ij', P, Jg, w_q) / L ** 2


# ---- what we measure: pressure on the substrate surface ----------------------------------------------------------------
j_top = round(H / h) - 1                                     # top row of substrate elements
q_top = slice(6, 9)                  # top row of quadrature points (Gauss: 0.11 h below the surface, Lobatto: on it)
xi = (np.asarray(disc.quad_points_coord_parametric)[0, q_top] + 1) / 2                # their x in the element, 0..1
N_edge = np.stack([2 * (xi - 0.5) * (xi - 1), 4 * xi * (1 - xi), 2 * xi * (xi - 0.5)])   # quadratic on the top edge


def surface_pressure(x, Fm, F, P):
    """current x and pressure -sigma_yy at the top quadrature points of the top substrate row, sorted by x"""
    u = x[:nb_u].reshape(u_f.s.shape)
    pos = np.einsum('ij,jnxy->inxy', Fm, Xref) + u                                  # current node positions
    xe = np.stack([pos[0, 0, :, j_top + 1], pos[0, 1, :, j_top + 1], np.roll(pos[0, 0, :, j_top + 1], -1)])
    xe[2, -1] += Fm[0, 0] * L                                                       # periodic neighbour
    xs = np.einsum('ae,ai->ie', N_edge, xe).ravel()                                 # [element, xi] -> flat
    Fq, Pq = F[:, :, q_top, :, j_top], P[:, :, q_top, :, j_top]                     # [i, j, 3, x]
    Jq = Fq[0, 0] * Fq[1, 1] - Fq[0, 1] * Fq[1, 0]
    syy = np.einsum('jqx,jqx->qx', Pq[1], Fq[1]) / Jq                               # (P F^T)_yy / J
    p = -syy.T.ravel()
    o = np.argsort(xs)
    return xs[o], p[o], pos


def compare_with_hertz(xs, p, xc, load):
    """the simulated pressure profile against Hertz at the same load (see the module docstring)"""
    a_H, p0_H = hz.hertz(load, R, Es) if load > 0 else (0.0, 0.0)
    near = np.abs(xs - xc) < 0.4 * L                                                # around the indenter tip
    pc = np.clip(p, 0, None) * near
    r = dict(a_H=a_H, p0_H=p0_H, p_max=p.max(), a_mom=0.0, e_prof=np.nan, p_out=np.nan)
    if pc.max() > 0:
        r['a_mom'] = hz.halfwidth_from_profile(xs, pc)
    if a_H > 0:
        pH = hz.pressure(xs - xc, a_H, p0_H)
        r['e_prof'] = np.sqrt(np.trapezoid((p - pH) ** 2 * near, xs) / np.trapezoid(pH ** 2, xs))
        outside = near & (np.abs(xs - xc) > 1.25 * a_H)
        r['p_out'] = np.abs(p[outside]).max() / p0_H if outside.any() else 0.0
    return r


# ---- start point of a load step: the increment goes into the solids, the third medium keeps its F -------------------
# min sum_q w_q J_g c |dF_mac + grad du|^2, c = 1 in the third medium, 1e-6 mu in the solids: one constant matrix
c_pred = np.choose(phase, [1.0, 1e-6 * MU[1], 1e-6 * MU[2]])
pred_solver = direct_solvers.symmetric_solver('auto')
free = np.setdiff1d(np.arange(nb_u), fixed)
pred_solver.factorise(assembly.assemble(lambda dG: push(pull(dG) * c_pred))[free][:, free])


def solid_predictor(deps):
    dF = np.zeros((2, 2, 1, 1, 1)); dF[1, 1] = -deps
    rhs = BT(np.broadcast_to(dF * c_pred, g_f.s.shape))
    du = np.zeros(nb_u)
    du[free] = pred_solver.solve(-rhs[free])
    return np.concatenate([du, [0.0]])


# ---- loading: big steps until just before the gap closes (eps = G0 / L), then small steps until a_H > a_max ----------
EPS_C = G0 / L
# mean strain after contact needed for a_max, estimated from P ~ a^2 E* / R and eps ~ P / E*: 0.008 for a = L/16, R = L
eps_range = 0.008 * (16 * args.a_max) ** 2 * (L / R)
eps_stop = args.eps_max if args.eps_max else EPS_C + 3 * eps_range + 0.02
d_contact = (0.1 * EPS_C + eps_range) / args.inc


def nominal_step(e):
    return 0.3 * EPS_C if e < 0.9 * EPS_C - 1e-12 else d_contact


x_cur, eps_cur, inc, halvings = np.zeros(nb_u + 1), 0.0, 0, 0
d = nominal_step(0.0)
gtol = 1e-3 * h * d_contact
hist = []
status = f'reached eps {eps_stop:.4f} before a_max'
t0 = time.time()
print(f'gap closes at eps = G0/L = {EPS_C:.4f}; contact steps {d_contact:.2e}; stop at a_Hertz > {args.a_max:g} L')
while eps_cur < eps_stop - 1e-12:
    d = min(d, nominal_step(eps_cur), eps_stop - eps_cur)
    if eps_cur < 0.9 * EPS_C - 1e-12:
        d = min(d, 0.9 * EPS_C - eps_cur)
    F_mac = np.eye(2); F_mac[1, 1] = 1 - (eps_cur + d)
    x_start = x_cur + solid_predictor(d)
    try:
        evaluate(x_start)                     # an inverted start point would look converged (gradient 0)
        res = solvers_nonlinear.trust_region_exact(fun, x_start, hess, gtol=gtol, maxiter=300, delta0=0.05,
                                                   delta_max=0.5, fixed=fixed, solver=direct, disp=False)
        ok = res.success and res.fun < 0.5 * INADMISSIBLE
        why = res.message
    except RuntimeError as err:
        ok, why = False, err
    if not ok:
        d *= 0.5
        halvings += 1
        print(f'  eps {eps_cur + 2 * d:.5f}: {why} -> step {d:.2e}')
        if d < d_contact / 64:
            status = 'stopped: load step too small'
            print('  step too small: stop'); break
        continue
    eps_cur += d
    x_cur = res.x.copy()
    Fm, F, P, W = evaluate(x_cur)
    Pm = mean_P(P)
    load = -Pm[1, 1] * L                                                              # load per unit length
    xs, p, pos = surface_pressure(x_cur, Fm, F, P)
    c = compare_with_hertz(xs, p, Fm[0, 0] * L / 2, load)
    J_tm = state['J'][:, phase == 0].min()
    hist.append(dict(eps=eps_cur, load=load, P_xx=Pm[0, 0], J_tm=J_tm, its=res.nit, **c,
                     xs=xs, p=p, pos=pos[:, 0].copy(), Fm=Fm.copy()))
    print(f'inc {inc:3d} eps {eps_cur:.5f} | P = {load:.3e} | a: Hertz {c["a_H"]:.4f}, sim {c["a_mom"]:.4f} | '
          f'p0: Hertz {c["p0_H"]:.4f}, sim {c["p_max"]:.4f} | profile error {c["e_prof"]:.3f} | '
          f'min J third medium {J_tm:.1e} | TR its {res.nit} | {time.time() - t0:.0f} s', flush=True)
    inc += 1
    d *= 2
    if c['a_H'] > args.a_max * L:
        status = 'reached a_max'
        break

# ---- save: all steps (npz) and the comparison at the last step (json) --------------------------------------------------
keys = [k for k in hist[0] if k not in ('xs', 'p', 'pos', 'Fm')]
data = {k: np.array([hh[k] for hh in hist]) for k in keys}
np.savez(os.path.join(out, 'hertz_tmc.npz'), **data,
         xs=np.array([hh['xs'] for hh in hist]), p=np.array([hh['p'] for hh in hist]),
         pos=np.array([hh['pos'] for hh in hist]), Fm=np.array([hh['Fm'] for hh in hist]), phase=phase, Xref=Xref[:, 0],
         R=R, L=L, h=h, H=H, G0=G0, Es=Es, n=n, grid=args.grid, quad=args.quad, shape=args.shape)
last = hist[-1]
summary = dict(parameters=vars(args) | dict(R=R), derived=dict(h=h, gap_rows=GAP_ROWS, G0=G0, H=H, E_star=Es),
               status=status, steps=len(hist), halvings=halvings, tr_iterations=int(data['its'].sum()),
               time_s=round(time.time() - t0, 1),
               last_step=dict(eps=last['eps'], P=last['load'], a_Hertz=last['a_H'], a_Hertz_over_h=last['a_H'] / h,
                              a_ratio=last['a_mom'] / last['a_H'], p0_ratio=last['p_max'] / last['p0_H'],
                              profile_error=last['e_prof'], p_outside=last['p_out'], min_J_third_medium=last['J_tm']))
with open(os.path.join(out, 'summary.json'), 'w') as f:
    json.dump(summary, f, indent=2, default=float)
print(f'{status} | last step: a/a_Hertz {summary["last_step"]["a_ratio"]:.3f}, p0/p0_Hertz '
      f'{summary["last_step"]["p0_ratio"]:.3f}, profile error {last["e_prof"]:.3f}, pressure outside '
      f'{last["p_out"]:.3f} p0 | saved {out}/ | {time.time() - t0:.0f} s')
if args.no_plot:
    sys.exit()

# ---- figure ------------------------------------------------------------------------------------------------------------
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

CM = ListedColormap(['#f4f4f4', '#b9c9dd', '#b03a2e'])        # third medium, substrate, indenter
fig, axs = plt.subplots(2, 2, figsize=(15, 10.5))
# 1. deformed contact zone at the last step (and the whole cell)
pc_ = last['pos']
q = np.empty((2, n + 1, n + 1)); a1, a2 = last['Fm'] @ [L, 0], last['Fm'] @ [0, L]
q[:, :n, :n] = pc_; q[:, n, :n] = pc_[:, 0] + a1[:, None]; q[:, :n, n] = pc_[:, :, 0] + a2[:, None]
q[:, n, n] = pc_[:, 0, 0] + a1 + a2
ax = axs[0, 0]
half = min(0.45 * L, max(3 * last['a_H'], 1.3 * last['a_mom']))
xc = last['Fm'][0, 0] * L / 2
yt = np.interp(xc, q[0][:, round(H / h)], q[1][:, round(H / h)])
ax.pcolormesh(q[0], q[1], phase, cmap=CM, vmin=-0.5, vmax=2.5, edgecolors='0.35', lw=0.15)
ax.set(xlim=(xc - half, xc + half), ylim=(yt - 0.4 * half, yt + 0.4 * half), xticks=[], yticks=[], aspect='equal',
       title=f'1. contact zone at the last step, P = {last["load"]:.4f} mu L\n'
             'grey: third medium, blue: substrate, red: indenter')
ins = ax.inset_axes([0.72, 0.6, 0.28, 0.4])
ins.pcolormesh(q[0], q[1], phase, cmap=CM, vmin=-0.5, vmax=2.5, edgecolors=(0, 0, 0, 0.15), lw=0.05)
ins.add_patch(plt.Rectangle((xc - half, yt - 0.4 * half), 2 * half, 0.8 * half, fill=False, ec='k', lw=1))
ins.set(xticks=[], yticks=[], aspect='equal')
# 2. pressure profiles against Hertz
ax = axs[0, 1]
ks = [k for k in range(len(hist)) if hist[k]['a_H'] > h]
ks = sorted(set(ks[int(i)] for i in np.linspace(0, len(ks) - 1, 4))) if ks else [len(hist) - 1]
for j, k in enumerate(ks):
    col = plt.cm.viridis(j / max(1, len(ks) - 1))
    hh = hist[k]
    xx = np.linspace(-2 * half, 2 * half, 600)
    ax.plot(hh['xs'] - hh['Fm'][0, 0] * L / 2, hh['p'], '.-', ms=3, lw=1, color=col,
            label=f'TMC, P = {hh["load"]:.4f} (a_Hertz = {hh["a_H"] / h:.1f} h)')
    ax.plot(xx, hz.pressure(xx, hh['a_H'], hh['p0_H']), '--', color=col, lw=1.5)
ax.set(xlim=(-half, half), xlabel='x / L (from the indenter tip)', ylabel='contact pressure / mu',
       title='2. pressure on the substrate (dots: TMC, dashed: Hertz at the same P)')
ax.legend(fontsize=8)
# 3. a and p0 against the load
ax = axs[1, 0]
m = data['a_H'] > 0.5 * h                          # after contact (before it the third medium carries a tiny load)
Pg = np.logspace(np.log10(data['load'][m].min()), np.log10(data['load'].max()), 100)
aH_, p0H_ = hz.hertz(Pg, R, Es)
ax.loglog(Pg, aH_, 'k-', lw=2, label='Hertz a')
ax.loglog(Pg, p0H_, 'k--', lw=2, label='Hertz p0')
ax.loglog(data['load'][m], data['a_mom'][m], 'o', color='#0072B2', mfc='none', ms=4, label='TMC a (moments)')
ax.loglog(data['load'][m], data['p_max'][m], 's', color='#D55E00', mfc='none', ms=4, label='TMC peak pressure')
ax.axhline(h, color='0.5', ls=':', lw=1, label='element size h')
ax.set(xlabel='load per unit length P / (mu L)', ylabel='a / L   and   p0 / mu', title='3. half-width and peak pressure')
ax.legend(fontsize=8)
# 4. errors against the contact size in elements
ax = axs[1, 1]
m = data['a_H'] > 0.5 * h
x_ = data['a_H'][m] / h
ax.axhspan(-5, 5, color='#d9f0d3', alpha=0.6, label='within 5 %')
ax.plot(x_, 100 * (data['a_mom'][m] / data['a_H'][m] - 1), 'o-', ms=3, label='a / a_Hertz - 1')
ax.plot(x_, 100 * (data['p_max'][m] / data['p0_H'][m] - 1), 's-', ms=3, label='p0 / p0_Hertz - 1')
ax.plot(x_, 100 * data['e_prof'][m], '^-', ms=3, label='profile error ||p - p_Hertz|| / ||p_Hertz||')
ax.plot(x_, 100 * data['p_out'][m], 'v-', ms=3, label='pressure outside 1.25 a_Hertz / p0_Hertz')
ax.axhline(0, color='k', lw=1)
vals = 100 * np.concatenate([data['a_mom'][m] / data['a_H'][m] - 1, data['p_max'][m] / data['p0_H'][m] - 1,
                             data['e_prof'][m], data['p_out'][m]])
ax.set(xlabel='a_Hertz / h (elements in the contact half-width)', ylabel='%',
       ylim=(max(-100, min(-20, 1.1 * np.nanmin(vals))), min(500, max(40, 1.1 * np.nanmax(vals)))),
       title='4. TMC against Hertz')
ax.legend(fontsize=8)
for a_ in axs.ravel()[1:]:
    a_.grid(alpha=0.3, which='both')
fig.suptitle(f'Hertz contact with the third medium: {args.shape} R = {R:g} L, n = {n}, {args.grid} grid, {args.quad} '
             f'quadrature, third medium mu = {args.tm_mu:g}, alpha = {args.alpha:g}, gap {GAP_ROWS} rows', fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(out, 'hertz_tmc.png'), dpi=110)
print(f'figure {out}/hertz_tmc.png')
