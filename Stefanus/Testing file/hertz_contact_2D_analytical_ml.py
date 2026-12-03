"""Hertz contact in 2D (plane strain), analytical solution: the reference for the third medium contact (TMC) runs.

A cylinder of radius R (the "ball" in 2D, axis out of plane) is pressed onto a flat elastic substrate with the load
P per unit length (force / thickness). Linear elastic, small strain, frictionless, substrate = half-space.
Johnson, Contact Mechanics (1985), Sec. 4.2-4.3; McEwen (1949) for the stresses below the surface.

    1/E* = (1 - nu1^2)/E1 + (1 - nu2^2)/E2       effective modulus (rigid cylinder: E* = 2 mu/(1 - nu) of the substrate)
    a    = sqrt(4 P R / (pi E*))                  contact half-width
    p0   = 2 P / (pi a) = a E* / (2 R)            peak pressure
    p(x) = p0 sqrt(1 - x^2/a^2)                   pressure on the contact, 0 outside
    g(x) = (|x| s - a^2 ln((|x| + s)/a)) / (2R),  s = sqrt(x^2 - a^2)   gap next to the contact (|x| > a)

x runs along the surface (contact centre at x = 0), z is the depth into the substrate, tension is positive.
In 2D the indentation depth is NOT a Hertz result (it depends on the size of the body, log term):
compare a(P), p(x) and g(x) with the simulation, not the depth.

Loading with a mean strain only (periodic cell)
-----------------------------------------------
The periodic solver can only prescribe the mean deformation gradient F (and <P> = 0 in other directions).
So the contact must lie on the load path of the mean strain: stack substrate and indenter in y.
    cell (L_x x L_y), from bottom to top: substrate (0 <= y <= H) | gap g0 filled with third medium |
    stiff indenter up to y = L_y, bonded (periodicity) to the bottom of the substrate of the cell above.
    The lower surface of the indenter is the circle of radius R near the tip (the "ball") and flattens further out:
    only the tip touches. See hertz_contact_2D_TMC_ml.py: there the grid is mapped so that its rows follow this
    surface exactly (a pixel staircase at the tip gives a flat punch, not Hertz).
Mean compression F_yy = 1 - eps with <P_xx> = 0 shortens the period L_y: first the gap closes (eps ~ g0 / L_y), then
the indenter is pushed into the substrate. Every horizontal cut carries the same force, so the load per unit length is
    P = |<P_yy>| L_x      (exact; the third medium beside the contact carries ~ mu_TM, i.e. nothing)
It is displacement control, so the run is stable. Differences from Hertz (keep them small): the contacts repeat
every L_x and the substrate has the thickness H on the indenter of the cell below (a << L_x, a << H), finite strain
(a << R).
Run `python hertz_contact_2D_analytical_ml.py` for the checks and the figure.
"""
import numpy as np


def e_star(mu, lam, mu2=np.inf, lam2=0.0):
    """Plane-strain effective modulus E* from the Lame constants of the substrate (and of the cylinder; inf: rigid)."""
    def compliance(m, l):
        return 0.0 if np.isinf(m) else (1.0 - (l / (2 * (l + m))) ** 2) / (m * (3 * l + 2 * m) / (l + m))
    return 1.0 / (compliance(mu, lam) + compliance(mu2, lam2))


def hertz(P, R, Es):
    """contact half-width a and peak pressure p0 for the load P per unit length"""
    a = np.sqrt(4.0 * P * R / (np.pi * Es))
    return a, 2.0 * P / (np.pi * a)


def pressure(x, a, p0):
    """contact pressure (positive = compression) on the surface"""
    return p0 * np.sqrt(np.clip(1.0 - (np.asarray(x, float) / a) ** 2, 0.0, None))


def gap(x, a, R):
    """distance between the deformed cylinder and the deformed substrate next to the contact (0 in the contact)"""
    x = np.abs(np.asarray(x, float))
    x = np.maximum(x, a)                                  # inside the contact: x = a gives g = 0
    s = np.sqrt(x ** 2 - a ** 2)
    return (x * s - a ** 2 * np.log((x + s) / a)) / (2.0 * R)


def stresses(x, z, a, p0):
    """sigma_xx, sigma_zz, sigma_xz below the surface (z >= 0, McEwen 1949); plane strain: sigma_yy = nu (sxx + szz)"""
    x, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(z, float))
    A = a ** 2 - x ** 2 + z ** 2
    root = np.sqrt(A ** 2 + 4 * x ** 2 * z ** 2)
    m = np.sqrt(np.clip(0.5 * (root + A), 0.0, None))
    n = np.sign(x) * np.sqrt(np.clip(0.5 * (root - A), 0.0, None))
    mn = m ** 2 + n ** 2
    q = np.divide(z ** 2 + n ** 2, mn, out=np.zeros_like(mn), where=mn > 0)
    r = np.divide(m ** 2 - z ** 2, mn, out=np.zeros_like(mn), where=mn > 0)
    return (-(p0 / a) * (m * (1 + q) - 2 * z), -(p0 / a) * m * (1 - q), -(p0 / a) * n * r)


def max_shear(sxx, szz, sxz):
    """in-plane principal shear stress tau_1"""
    return np.sqrt((0.5 * (sxx - szz)) ** 2 + sxz ** 2)


def halfwidth_from_profile(x, p):
    """a of a simulated pressure profile from its moments (Hertz: int p x^2 / int p = a^2 / 4); no threshold needed"""
    w = np.trapezoid(p, x)
    xc = np.trapezoid(p * x, x) / w
    return 2.0 * np.sqrt(np.trapezoid(p * (x - xc) ** 2, x) / w)


def _flamant(x, z, a, p0, nq=4000):
    """the same stresses by superposing line loads (Flamant) over p(s): an independent check of the formulas"""
    th = (np.arange(nq) + 0.5) * np.pi / nq
    s, w = a * np.cos(th), p0 * a * np.sin(th) ** 2 * np.pi / nq          # load p(s) ds of each line load
    dx, zz = x[..., None] - s, z[..., None]
    k = -2.0 / np.pi * w / (dx ** 2 + zz ** 2) ** 2
    return (k * dx ** 2 * zz).sum(-1), (k * zz ** 3).sum(-1), (k * dx * zz ** 2).sum(-1)


if __name__ == '__main__':
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Rectangle

    R, MU, LAM = 1.0, 1.0, 1.5                         # cylinder radius; substrate mu, lambda (nu = 0.3); rigid cylinder
    Es = e_star(MU, LAM)
    P = np.pi * Es * 0.1 ** 2 / (4 * R)                # load for a = 0.1 R
    a, p0 = hertz(P, R, Es)
    print(f'E* = {Es:.4f} | P = {P:.5f} -> a = {a:.4f} R, p0 = {p0:.4f} mu')

    # ---- checks ----------------------------------------------------------------------------------------------------
    xs = np.linspace(-3 * a, 3 * a, 61)[:, None]; zs = np.linspace(0.1 * a, 3 * a, 30)[None, :]
    err = max(np.abs(s1 - s2).max() for s1, s2 in zip(stresses(xs, zs, a, p0), _flamant(xs, zs, a, p0))) / p0
    xq = np.linspace(-a, a, 20001)
    zq = np.linspace(0, 3 * a, 30001)
    t_axis = max_shear(*stresses(0 * zq, zq, a, p0))
    xg = np.linspace(-4 * a, 4 * a, 801)
    th = (np.arange(20000) + 0.5) * np.pi / 20000      # surface displacement by superposing line loads:
    u = -(2 / (np.pi * Es)) * (p0 * a * np.sin(th) ** 2 * np.pi / 20000 *     # u_z(x) = -2/(pi E*) int p(s) ln|x-s| ds
                               np.log(np.abs(xg[:, None] - a * np.cos(th)))).sum(-1)
    g_num = xg ** 2 / (2 * R) + u - u[400]             # gap = initial gap x^2/2R + displacement (approach: g(0) = 0)
    print(f'check: int p dx / P = {np.trapezoid(pressure(xq, a, p0), xq) / P:.6f} (1) | '
          f'McEwen vs line loads: max |diff| = {err:.1e} p0 | sigma_zz(x, 0) = -p(x): '
          f'{np.abs(stresses(xq, 0 * xq, a, p0)[1] + pressure(xq, a, p0)).max():.1e} p0')
    print(f'check: max tau_1 = {t_axis.max() / p0:.4f} p0 at z = {zq[t_axis.argmax()] / a:.3f} a (Johnson: 0.300, 0.78) | '
          f'gap formula vs line loads: max |diff| = {np.abs(gap(xg, a, R) - g_num).max() / (a ** 2 / R):.1e} a^2/R | '
          f'a from the profile moments = {halfwidth_from_profile(xq, pressure(xq, a, p0)) / a:.6f} a')

    # ---- figure ----------------------------------------------------------------------------------------------------
    fig, ax = plt.subplots(2, 3, figsize=(17, 9.5))
    x = np.linspace(-3 * a, 3 * a, 601)
    ax[0, 0].plot(x / a, pressure(x, a, p0) / p0, color='#0072B2', lw=2)
    ax[0, 0].set(xlabel='x / a', ylabel='p / p0', title='1. contact pressure p(x) = p0 sqrt(1 - x²/a²)')
    ax[0, 1].plot(x / a, gap(x, a, R) / (a ** 2 / R), color='#D55E00', lw=2, label='Hertz g(x)')
    ax[0, 1].plot(xg / a, g_num / (a ** 2 / R), 'k:', lw=1.5, label='check: superposed line loads')
    ax[0, 1].plot(x / a, x ** 2 / (2 * R) / (a ** 2 / R) - (x ** 2 / (2 * R) / (a ** 2 / R)).min(), color='0.6', lw=1,
                  ls='--', label='rigid shape x²/2R (no deformation)')
    ax[0, 1].set(xlabel='x / a', ylabel='gap / (a²/R)', title='2. gap between cylinder and substrate\n'
                 '(TMC: thickness of the third medium next to the contact)', ylim=(0, 2.5), xlim=(-3, 3))
    ax[0, 1].legend(fontsize=8)
    X, Z = np.meshgrid(np.linspace(-3 * a, 3 * a, 301), np.linspace(1e-6, 3 * a, 151))
    sxx, szz, sxz = stresses(X, Z, a, p0)
    for k, (f, lev, name) in enumerate([(szz, np.linspace(-1, 0, 11), 'sigma_zz / p0 (vertical stress)'),
                                        (max_shear(sxx, szz, sxz), np.linspace(0, 0.3, 13), 'tau_1 / p0 (max shear)')]):
        axk = ax[0, 2] if k == 0 else ax[1, 0]
        cs = axk.contourf(X / a, Z / a, f / p0, levels=lev, cmap='Blues_r' if k == 0 else 'Oranges')
        fig.colorbar(cs, ax=axk)
        axk.plot([-1, 1], [0, 0], color='k', lw=4, solid_capstyle='butt')
        axk.invert_yaxis(); axk.set_aspect('equal')
        axk.set(xlabel='x / a', ylabel='depth z / a', title=f'{3 + k}. {name} below the surface')
    ax[1, 0].plot(0, zq[t_axis.argmax()] / a, 'k+', ms=12)
    ax[1, 0].annotate(f'max {t_axis.max() / p0:.3f} p0\nat z = {zq[t_axis.argmax()] / a:.2f} a', (0, zq[t_axis.argmax()] / a),
                      (0.5, 2.4), fontsize=8, arrowprops=dict(arrowstyle='->'))
    Ps = np.logspace(-4, -1, 50) * Es * R
    ax[1, 1].loglog(Ps / (Es * R), hertz(Ps, R, Es)[0] / R, color='#0072B2', lw=2)
    ax[1, 1].axhspan(0.2, 1, color='0.9'); ax[1, 1].text(2e-4, 0.3, 'a/R > 0.2: small-strain Hertz not valid', fontsize=8)
    ax[1, 1].set(xlabel='P / (E* R)', ylabel='a / R', title='5. contact half-width a ~ sqrt(P) (slope 1/2)')
    ax[1, 1].grid(alpha=0.3, which='both')

    # sketch: periodic cell under mean strain
    s = ax[1, 2]; Lx = Ly = 4.0; H, g0 = 2.3, 0.3; y_tip = H + g0
    xb = np.linspace(0, Lx, 201); ub = np.abs(xb - Lx / 2)                  # indenter surface: circle, then flat
    s1, d1 = R - np.sqrt(0.75), 0.5 / np.sqrt(0.75)
    yb = y_tip + np.where(ub <= 0.5, R - np.sqrt(R ** 2 - np.minimum(ub, R) ** 2),
                          np.where(ub <= 1.0, s1 + d1 * (ub - 0.5) - d1 * (ub - 0.5) ** 2, s1 + 0.25 * d1))
    for ix in range(2):
        for iy in range(2):
            ox, oy = ix * Lx, iy * Ly
            s.add_patch(Rectangle((ox, oy), Lx, Ly, fc='#f4f4f4', ec='0.75', lw=0.5))            # third medium
            s.add_patch(Rectangle((ox, oy), Lx, H, fc='#b9c9dd'))                                 # substrate
            s.add_patch(Polygon(np.column_stack([np.r_[xb, Lx, 0] + ox, np.r_[yb, Ly, Ly] + oy]),
                                fc='#b03a2e'))                                                    # indenter
    s.add_patch(Rectangle((0, 0), Lx, Ly, fill=False, ec='k', lw=2))
    for xa in (Lx / 2, Lx * 1.5):
        s.annotate('', (xa, 2 * Ly + 0.1), (xa, 2 * Ly + 1.0), arrowprops=dict(arrowstyle='->', lw=2))
        s.annotate('', (xa, -0.1), (xa, -1.0), arrowprops=dict(arrowstyle='->', lw=2))
    s.text(Lx, 2 * Ly + 1.2, 'mean strain F_yy = 1 - eps,  <P_xx> = 0', ha='center', fontsize=9)
    s.text(Lx, -1.6, 'load per unit length  P = |<P_yy>| L_x', ha='center', fontsize=9)
    s.text(Lx / 2, 1.0, 'substrate', ha='center', fontsize=9)
    s.annotate('stiff indenter:\ncircle R at the tip', (Lx / 2 + 0.3, y_tip + 0.15), (2 * Lx + 0.5, 2.6), fontsize=8,
               arrowprops=dict(arrowstyle='->', color='0.3'))
    s.annotate('third medium\n(gap g0)', (0.6, y_tip + 0.1), (2 * Lx + 0.5, 0.6), fontsize=8,
               arrowprops=dict(arrowstyle='->', color='0.3'))
    s.annotate('bonded to the\ncell above', (Lx / 2 + 1.2, Ly), (2 * Lx + 0.5, 5.0), fontsize=8,
               arrowprops=dict(arrowstyle='->', color='0.3'))
    s.set_xlim(-0.3, 2 * Lx + 3.2); s.set_ylim(-2, 2 * Ly + 1.8); s.set_aspect('equal'); s.axis('off')
    s.set_title('6. how to load it with a mean strain: 2 x 2 periodic cells,\n'
                'the compression closes the gap and pushes the indenter in')
    fig.suptitle(f'Hertz contact in 2D, plane strain: rigid cylinder on an elastic half-space '
                 f'(nu = 0.3, E* = {Es:.3f} mu, a = {a / R:.2f} R, p0 = {p0:.3f} mu)', fontsize=12)
    fig.tight_layout()
    fig.savefig('hertz_contact_2D_analytical_ml.png', dpi=130)
    print('figure hertz_contact_2D_analytical_ml.png')
