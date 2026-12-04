# Phase-field fracture (AT1 and AT2)

Examples: [`examples/phase_field_fracture/`](../../examples/phase_field_fracture/)

| File | What it shows |
|---|---|
| `example_2D_phase_field_fracture_AT1_AT2.py` | a periodic porous cell under macroscopic strain (sections 1-2) |
| `example_2D_phase_field_fracture_notched_plate.py` | the single-edge-notched tension test: a plate pulled by its grips, on a regular and a graded grid, against Griffith (section 3) |

A periodic cell with a soft circular pore (stiffness ratio $10^{-3}$) is loaded in uniaxial macroscopic strain
$\bar{\varepsilon} = t\, e_x \otimes e_x$, which increases step by step. A crack nucleates at the poles of the pore
and runs through the ligaments perpendicular to the load. The example prints the homogenized stress–strain curve and
plots it with the final damage field.

```
MODEL=AT2 SPLIT=amor N=64 STEPS=40 python example_2D_phase_field_fracture_AT1_AT2.py      # defaults
MODEL=AT1 mpirun -n 4 python example_2D_phase_field_fracture_AT1_AT2.py
```

## 1. Model (`muFFTTO.phase_field_fracture`)

The unknowns are the periodic displacement fluctuation $\tilde u$ and the damage $d \in [0, 1]$:

$$
\Pi(\tilde u, d) = \int_\Omega g(d)\, \psi^+(\varepsilon) + \psi^-(\varepsilon) \, dx
 + \frac{G_c}{c_w} \int_\Omega \frac{w(d)}{\ell} + \ell\, |\nabla d|^2 \, dx,
\qquad \varepsilon = \bar{\varepsilon} + \nabla^s \tilde u,
\qquad g(d) = (1-d)^2 + k .
$$

* **AT2** (Bourdin, Francfort & Marigo 2000): $w(d) = d^2$, $c_w = 2$.
* **AT1** (Pham, Amor, Marigo & Maurini 2011): $w(d) = d$, $c_w = 8/3$; elastic up to $\psi_c = 3 G_c / (16 \ell)$.

`CrackDensity(model, Gc, l)` holds the coefficients; `degradation(d, k)` is $g$.

**Energy splits** (`elastic_energy(strain, lam, mu, split)`), only $\psi^+$ drives the crack:

* `'amor'` (Amor, Marigo & Maurini 2009): $\psi^+ = \frac{K}{2} \langle \mathrm{tr}\, \varepsilon \rangle_+^2 + \mu\,
  \varepsilon_{\mathrm{dev}} : \varepsilon_{\mathrm{dev}}$, $K = \lambda + 2\mu / d_{\mathrm{dim}}$;
* `'spectral'` (Miehe, Welschinger & Hofacker 2010): $\psi^+ = \frac{\lambda}{2} \langle \mathrm{tr}\, \varepsilon
  \rangle_+^2 + \mu \sum_i \langle \varepsilon_i \rangle_+^2$;
* `'none'`: $\psi^+ = \psi_0$.

**Irreversibility**: the history field $H = \max(H_{n-1}, \psi^+, \psi_c)$ (`update_history`, Miehe, Hofacker &
Welschinger 2010).

**Hybrid formulation** (Ambati, Gerasimov & De Lorenzis 2015): the elastic problem uses the isotropic degradation
$\mathbb C(d) = g(d)\, s(x)\, \mathbb C_0$, so it stays linear; only $H$ drives the crack.

## 2. Staggered scheme

Per load step, repeated until $\max|d - d_{\rm old}| < 10^{-3}$:

1. **elasticity** $B^T W\, g(d) s \mathbb C_0\, B \tilde u = -B^T W\, g(d) s \mathbb C_0\, \bar\varepsilon$: CG with the
   dual preconditioner `preconditioners.Dual(disc_u, C_0, material)`, $G\,K(\mathbb C_0 / (g s))\,G$ (the material is
   the `ScaledMaterial` $g(d) s(x) \mathbb C_0$, the dual follows it without an update);
2. **history** $H = \max(H_{n-1}, \psi^+(\varepsilon), \psi_c)$;
3. **damage** (`CrackDensity.apply_operator`, `CrackDensity.rhs`)

   $$
   \big[\,2 G_c \ell / c_w\; B^T W B + N^T W (\text{reaction} + 2H) N\,\big]\, d = N^T W\, (2H - \text{offset}),
   $$

   AT2: $G_c \ell$, reaction $G_c/\ell$, offset 0; AT1: $\tfrac34 G_c \ell$, reaction 0, offset $3G_c/(8\ell)$, $d$
   clipped to $[0, 1]$. CG with the Green preconditioner of the homogeneous operator
   (`preconditioners.Green(disc_d, operator=..., invert_zero_mode=True)`; its mass term makes the zero mode regular).

Every solve is `solvers.conjugate_gradients`: energy-error stop, relative tolerance $10^{-6}$, adaptive delay with
minimum 10.

The damage lives on a scalar ('conductivity') discretization of the same grid as the displacement; both have the
same MPI decomposition, so quadrature arrays are shared with `.s[...]`.

The studies built on this model (fatigue, ASR, battery particles, PF-CZM, sintering, fibres, polycrystals) are in
the separate repository `muFFTTO-dual-preconditioner`.

## 3. A notched plate pulled by its grips: `example_2D_phase_field_fracture_notched_plate.py`

The benchmark of Miehe, Hofacker & Welschinger (2010): a square plate of side 1 mm with a horizontal notch from the
left face to the centre, plane strain, $\lambda = 121.15$, $\mu = 80.77$ kN/mm², $G_c = 2.7\cdot10^{-3}$ kN/mm,
AT2 with $\ell = 0.015$ mm, the spectral split. The bottom face is clamped, the top face is held by a grip that moves
up by $\delta$.

**The body and its grips** ([boundary conditions](boundary_conditions.md)):

```python
plate = domain.Domain([1, 1], 'elasticity', boundaries={'bottom': 'clamped', 'top': 'clamped',
                                                        'left': 'free', 'right': 'free'}, void_thickness=1 / 32)
bc = disc_u.boundary_constraints()                 # both grips
bc.set_prescribed_values(delta * pull)             # u = (0, delta) on the top face, in every load step
M_u = preconditioners.CorrectedGreen(disc_u, C_0, bc, formulation='small_strain')
```

The elastic step of the staggered scheme is $QK(d)Q\,u = -QK(d)P u_D$ (CG, corrected Green); the force of the grip is
the reaction `bc.reactions(K_u, u)` summed over the top face. The damage lives on a second, scalar discretization of
a `Domain` with the same frame. The notch (the row of pixels just below $y = 1/2$, left of the centre) and the void
frame have no material, $s(x) = 0$: the elastic material is $g(d)\,s(x)\,\mathbb C_0$, and the damage equation holds in
the material only (`solid_q` of `CrackDensity.apply_operator` and `CrackDensity.rhs`), with the natural boundary
condition on all faces of the plate and of the notch.

**Grids.** The regular grid has $h = 1/N$. The adapted grid has the same number of nodes and moves the rows towards
the crack path,

$$y = s - \frac{\alpha}{2\pi}\sin\big(2\pi(s - \tfrac12)\big),\qquad s\in[0,1],\ \alpha = \tfrac34,$$

so the rows are $h/4$ apart at the crack and $7h/4$ at the grips
(`grid_adaptation.graded(disc, focus=(None, 0.5), strength=alpha)`). The faces stay planar, and both
discretizations get the same vertices with `set_grid_deformation`.

**Check: Griffith.** A crack of length $a$ in a plate held by its grips grows when the energy release rate
$G = \tfrac12 F^2\,\mathrm dC/\mathrm da$ reaches the toughness, with the compliance $C(a) = \delta/F$. The script
computes $\mathrm dC/\mathrm da$ from two elastic solves, with the notch one pixel shorter and one pixel longer. It
also measures the toughness the grid dissipates: the crack energy
$\Gamma = \int G_c/2\,(d^2/\ell + \ell|\nabla d|^2)\,\mathrm dx$ in a band of $\pm0.1$ mm along the crack path at the
end, divided by the crack length. On a grid AT2 dissipates about $G_c(1 + h/(2\ell))$, with $h$ the spacing across
the crack. The Griffith force with that toughness is $F_c = \sqrt{2\,\Gamma/(1-a)\,/\,C'(a)}$.

Results:

| grid | pixels | dissipated toughness | peak force | at $\delta$ | peak / $F_c$ |
|---|---|---|---|---|---|
| regular | 64 × 64 | 1.62 $G_c$ | 0.715 kN | 5.72e-3 mm | 0.87 |
| adapted | 64 × 64 | 1.17 $G_c$ | 0.697 kN | 5.42e-3 mm | 1.00 |
| regular | 128 × 128 | 1.32 $G_c$ | 0.690 kN | 5.42e-3 mm | 0.93 |
| adapted | 128 × 128 | 1.10 $G_c$ | 0.693 kN | 5.40e-3 mm | 1.02 |

The graded grid of 64 × 64 pixels gives the peak of the regular grid of 128 × 128 pixels, and its peak is Griffith's
force with the toughness it dissipates. Zhou et al. (2019, arXiv:1902.05922) show the crack of this test with
$\ell = 0.015$ mm running between $\delta = 5.3\cdot10^{-3}$ and $5.8\cdot10^{-3}$ mm.

The step in which the crack runs through the plate needs hundreds of staggered iterations; at the limit (500) the
step is accepted and the following steps finish the crack. The Green preconditioners see the regular grid, so on the
graded grid CG needs more iterations per solve.

```
python example_2D_phase_field_fracture_notched_plate.py                 # N = 64, both grids
N=128 GRIDS=adapted mpirun -n 4 python example_2D_phase_field_fracture_notched_plate.py
```
