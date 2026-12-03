"""Hertz contact simulated with the third medium (TMC) in a periodic cell loaded by a mean strain only (Martin, ml).

The test of TMC against the analytical solution in hertz_contact_2D_analytical_ml.py (same folder).
Periodic cell L x L (L = 4 R), from bottom to top:
    substrate (0 <= y <= H) | gap of G0 = 4 rows of third medium | stiff indenter (mu 1000) up to y = L,
    bonded to the substrate of the cell above (periodicity).
The lower surface of the indenter is the circle of radius R for |x - L/2| <= R/2 (the "ball"; contact up to a ~ R/4)
and then flattens smoothly (quadratic, C1) to a constant height S2 = 0.28 R above the tip for |x - L/2| >= R.
Load: mean compression F_yy = 1 - eps, <P_xx> = 0 (F_xx is an unknown). First the gap closes (eps = G0/L), then the
indenter is pushed into the substrate. Load per unit length P = |<P_yy>| L. Contact pressure = -sigma_yy (Cauchy) at
the top Gauss points of the top row of substrate elements (0.11 h below the surface).

Grid: a smooth map of the regular grid, x' = x, y' = y + s(x) psi(y) (s = height of the indenter surface above its
tip, psi = 0 in the substrate, 0 -> 1 across the gap rows, 1 -> 0 from the tip to the top of the cell). The row above
the gap lands exactly on the indenter surface: no pixel staircase, no corners, J_g >= 0.75. Integrals are pulled back
to the regular grid with F_g and J_g (functions pull / push), as in TR_SRI_..._ml_adapted_grid.py.
Why not muFFTTO.grid_adaptation here: the contact pressure is extremely sensitive to the shape of the surface. The
staircase of the pixel grid steps up one row at |x| ~ sqrt(R h), inside the contact zone; the 'zecevic' grid left the
nodes there up to 0.1 h off the circle (or inverted Q2 elements with less safeguard), and that gave +-20 % spikes in the
pressure at |x| ~ sqrt(R h). A body-fitted map is exact for this simple shape.

Q2 elements, full integration, neo-Hookean, TMC with the HuHu-LuLu regularization in the third medium, trust region
with exact subproblems (sparse direct solver), the lateral stretch as a bordered unknown, solid-phase start point.

Run:  python hertz_contact_2D_TMC_ml.py -n 128          (results in ./hertz_tmc_n128/hertz_tmc.npz)
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.abspath(os.path.join(HERE, '..', '..'))]       # this folder, the muFFTTO root

from muFFTTO import domain, direct_solvers, solvers_nonlinear, sparse_assembly
import hertz_contact_2D_analytical_ml as hz

parser = argparse.ArgumentParser(description='Hertz contact with third medium contact, periodic cell, mean strain')
parser.add_argument('-n', type=int, default=128, help='elements per side of the cell (multiple of 4)')
parser.add_argument('-inc', type=int, default=40, help='load steps from just before contact to eps_max')
parser.add_argument('--eps_max', type=float, default=None, help='final mean compression (default G0/L + 0.025)')
parser.add_argument('--a_max', type=float, default=0.25, help='stop when the Hertz half-width a(P) > a_max R')
parser.add_argument('--gap', type=int, default=4, help='initial gap = rows of third medium')
parser.add_argument('--tm_mu', type=float, default=1e-6, help='shear modulus of the third medium / mu_substrate')
parser.add_argument('--grid', choices=['mapped', 'pixel'], default='mapped',
                    help="'mapped': rows follow the indenter surface; 'pixel': regular grid, phase of the pixel centre")
parser.add_argument('--out', default=None, help='output folder (default ./hertz_tmc_n<n>, ./hertz_tmc_pixel_n<n>)')
args = parser.parse_args()

# ---- geometry (lengths in units of R) ----------------------------------------------------------------------------------
n = args.n
R, L = 1.0, 4.0
h = L / n
G0 = args.gap * h                                  # initial gap at the tip
Y_TIP = round((L - 1.2 * R) / h) * h               # tip of the indenter (a grid row): 1.2 R of indenter above it
H = Y_TIP - G0                                     # substrate thickness
X1, X2 = 0.5 * R, 1.0 * R                          # circle for |x - L/2| <= X1, flat for >= X2
S1, D1 = R - np.sqrt(R ** 2 - X1 ** 2), X1 / np.sqrt(R ** 2 - X1 ** 2)
S2 = S1 + 0.5 * D1 * (X2 - X1)
assert n % 4 == 0


def surface_height(x):
    """height s(x) of the indenter surface above its tip (periodic in x)"""
    u = np.abs(np.mod(x, L) - L / 2)
    circle = R - np.sqrt(np.clip(R ** 2 - u ** 2, 0, None))
    blend = S1 + D1 * (u - X1) - 0.5 * D1 * (u - X1) ** 2 / (X2 - X1)       # slope D1 -> 0, C1 at X1 and X2
    return np.where(u <= X1, circle, np.where(u <= X2, blend, S2))


def psi(y):
    """0 in the substrate, 0 -> 1 across the gap, 1 -> 0 from the tip to the top of the cell"""
    return np.where(y <= H, 0.0, np.where(y <= Y_TIP, (y - H) / G0, (L - y) / (L - Y_TIP)))


# ---- materials (stresses in units of mu of the substrate) -------------------------------------------------------------
MU = {0: args.tm_mu, 1: 1.0, 2: 1000.0}        # 0 third medium, 1 substrate, 2 indenter
LAM = {k: 1.5 * v for k, v in MU.items()}      # lambda / mu = 1.5: nu = 0.3
REG_ALPHA = 1e-6                               # HuHu-LuLu regularization k_r = alpha L^2 mu (Frederiksen et al. 2025)
Es = hz.e_star(MU[1], LAM[1], MU[2], LAM[2])   # Hertz effective modulus (indenter 1000x stiffer: 0.1 % from rigid)
out = args.out or ('hertz_tmc_n' if args.grid == 'mapped' else 'hertz_tmc_pixel_n') + str(n)
os.makedirs(out, exist_ok=True)
print(f'cell {L} x {L} R, n = {n} (h = R/{R / h:.0f}), gap {G0 / h:.0f} h, substrate H = {H:.3f} R, indenter '
      f'{L - Y_TIP:.3f} R | E* = {Es:.4f} mu | third medium mu = {args.tm_mu:g}')

# ---- discretization and the body-fitted grid ---------------------------------------------------------------------------
cell = domain.PeriodicUnitCell(domain_size=[L, L], problem_type='elasticity')
disc = domain.Discretization(cell=cell, nb_of_pixels_global=(n, n), discretization_type='finite_element',
                             element_type='biquadratic_rectangle')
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
assert Jg.min() > 0
Fg_inv = np.stack([np.stack([Fg[1, 1], -Fg[0, 1]]), np.stack([-Fg[1, 0], Fg[0, 0]])]) / Jg
Xref = Xn + np.asarray(grid_disp.s)                                               # reference positions of the nodes
print(f'grid map: J_g in [{Jg.min():.3f}, {Jg.max():.2f}] (sum w J_g = {float((Jg * np.asarray(disc.quadrature_weights)[:, None, None]).sum()):.6f}, cell area {L * L})')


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
assembly = sparse_assembly.SparseAssembly(disc)
k_r = REG_ALPHA * L ** 2 * MU[1]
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
q_top = slice(6, 9)                                          # Gauss points t = 0.887 (0.11 h below the surface)
xi = np.array([0.1127, 0.5, 0.8873])
N_edge = np.stack([2 * (xi - 0.5) * (xi - 1), 4 * xi * (1 - xi), 2 * xi * (xi - 0.5)])   # quadratic on the top edge


def surface_pressure(x, Fm, F, P):
    """current x and pressure -sigma_yy at the top Gauss points of the top substrate row, sorted by x"""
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


# ---- start point of a load step: the increment goes into the solids, the third medium keeps its F -------------------
# (an affine increment would invert the nearly closed gap elements; the same idea as PREDICTOR = 'solid' in the
# _ml_fix_and_suggestions script): min sum_q w_q J_g c |dF_mac + grad du|^2, c = 1 in the third medium, 1e-6 mu else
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


# ---- loading: big steps until just before the gap closes (eps = G0 / L), then --inc steps -----------------------------
EPS_C = G0 / L
eps_max = args.eps_max if args.eps_max else EPS_C + 0.025
d_contact = (eps_max - 0.9 * EPS_C) / args.inc


def nominal_step(e):
    return 0.3 * EPS_C if e < 0.9 * EPS_C - 1e-12 else d_contact


x_cur, eps_cur, inc = np.zeros(nb_u + 1), 0.0, 0
d = nominal_step(0.0)
gtol = 1e-3 * h * d_contact
hist = []
t0 = time.time()
print(f'gap closes at eps = G0/L = {EPS_C:.4f}; load to eps {eps_max:.4f}, contact steps {d_contact:.2e}')
while eps_cur < eps_max - 1e-12:
    d = min(d, nominal_step(eps_cur), eps_max - eps_cur)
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
        print(f'  eps {eps_cur + 2 * d:.5f}: {why} -> step {d:.2e}')
        if d < d_contact / 64:
            print('  step too small: stop'); break
        continue
    eps_cur += d
    x_cur = res.x.copy()
    Fm, F, P, W = evaluate(x_cur)
    Pm = mean_P(P)
    load = -Pm[1, 1] * L                                                              # load per unit length
    xs, p, pos = surface_pressure(x_cur, Fm, F, P)
    a_H, p0_H = hz.hertz(load, R, Es) if load > 0 else (0.0, 0.0)
    near = np.abs(xs - xs[np.argmax(p)]) < L / 4
    pc = np.clip(p, 0, None) * near
    a_mom = hz.halfwidth_from_profile(xs, pc) if pc.max() > 0 else 0.0
    in_c = np.where(pc > 0.02 * pc.max())[0] if pc.max() > 0 else []
    a_thr = 0.5 * (xs[in_c[-1]] - xs[in_c[0]]) if len(in_c) else 0.0
    J_tm = state['J'][:, phase == 0].min()
    hist.append(dict(eps=eps_cur, load=load, P_xx=Pm[0, 0], a_H=a_H, p0_H=p0_H, a_mom=a_mom, a_thr=a_thr,
                     p_max=p.max(), J_tm=J_tm, its=res.nit, xs=xs, p=p, pos=pos[:, 0].copy(), Fm=Fm.copy()))
    print(f'inc {inc:3d} eps {eps_cur:.5f} | P = {load:.3e} | a: Hertz {a_H:.4f}, sim {a_mom:.4f} (moments) '
          f'{a_thr:.4f} (2 % threshold) | p0: Hertz {p0_H:.4f}, sim {p.max():.4f} | <P_xx> {Pm[0, 0]:+.1e} | '
          f'min J third medium {J_tm:.2e} | TR its {res.nit} | {time.time() - t0:.0f} s', flush=True)
    inc += 1
    d *= 2
    if a_H > args.a_max * R:
        break

keys = [k for k in hist[0] if k not in ('xs', 'p', 'pos', 'Fm')]
np.savez(os.path.join(out, 'hertz_tmc.npz'), **{k: np.array([hh[k] for hh in hist]) for k in keys},
         xs=np.array([hh['xs'] for hh in hist]), p=np.array([hh['p'] for hh in hist]),
         pos=np.array([hh['pos'] for hh in hist]), Fm=np.array([hh['Fm'] for hh in hist]), phase=phase, Xref=Xref[:, 0],
         R=R, L=L, h=h, H=H, G0=G0, Es=Es, n=n, grid=args.grid)
print(f'saved {out}/hertz_tmc.npz | {time.time() - t0:.0f} s')
