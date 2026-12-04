# Internal contact with the third-medium method

Examples: [`examples/internal_contact/`](../../examples/internal_contact/)

| File | Role |
|---|---|
| `example_2D_third_medium_contact_mean_strain.py` | a periodic cell loaded by a mean shear, trust-region Newton-CG |
| `example_2D_third_medium_contact_dirichlet.py` | the same frame as a body held by two grips (Dirichlet conditions) |
| `Example_2d_third_medium_contact_tr_minimal_net_cdf.py` | the mean-shear problem on 128 x 128 pixels with NetCDF output for muEye |
| `read_tmc.py` | reader and summary/plot tool for the NetCDF output |

The first two scripts have the same structure, block by block; only the load differs.

Background: [cell problem](../theory.md#1-periodic-homogenization-the-cell-problem),
[finite-strain elasticity](../theory.md#3-finite-strain-elasticity),
[FE on a pixel grid](../theory.md#4-finite-element-discretization-on-a-pixel-grid),
[solving](../theory.md#5-assembling-and-solving-the-linear-system),
[bodies with faces](../theory.md#9-bodies-with-faces-non-periodic-boundary-conditions),
[notation](../theory.md#10-notation-and-array-conventions).

## Physics: third-medium contact (TMC)

The cell contains a stiff solid (a square frame with two "sticks" reaching into
an internal cavity). When the cell is sheared, the sticks move
towards each other and touch. The method does not detect contact surfaces.
Instead, the cavity is filled with a **third medium**: the same hyperelastic
material, but $k_v=10^{-5}$ times softer. While the gap is open, this medium carries
practically no load. As the gap closes it is compressed towards $\det F\to 0$. The
$\ln J$ terms of the neo-Hookean energy then blow up, and the medium transmits the
contact pressure through the continuum. The problem remains a single finite-strain
boundary-value problem on the pixel grid.

A very soft medium under extreme compression gets badly distorted elements
and spurious modes. A **regularization** penalizes the curvature of the
displacement (the "HuHu-LuLu" term). It uses the second gradient
$\mathbb H u=\nabla\nabla u$ minus its trace part, the Laplacian $\mathbb L u=\Delta u$:

$$\Pi_r(\tilde u)=\frac{k_r}{2}\int_\Omega\Big(\mathbb H\tilde u:\mathbb H\tilde u-\frac1d\,\mathbb L\tilde u\cdot\mathbb L\tilde u\Big)\,\mathrm dx,
\qquad k_r=\alpha\,L^2\Big(K+\tfrac43 G\Big),\ \alpha=10^{-6}.$$

In these scripts $k_r$ is uniform over the whole cell (matrix and third medium).
It acts only on the fluctuation, since the affine part has zero second gradient.

## What is solved

The material is the compressible neo-Hookean model `material_models.NeoHookean`,

$$W(F)=\frac{\lambda_L}{2}(\ln J)^2+\frac{\mu}{2}(F:F-d)-\mu\ln J,\qquad P=\lambda_L\ln J\,F^{-T}+\mu(F-F^{-T}),$$

with the Lamé fields of the solid ($E=100,\ \nu=0.3$) and of the third medium ($k_v$ times softer). For every load
factor $\lambda$ the state minimizes

$$\Pi(u)=\int_\Omega W(F)\,\mathrm dx+\frac{k_r}{2}\int_\Omega\Big(\mathbb H u:\mathbb H u-\frac1d\,\mathbb L u\cdot\mathbb L u\Big)\,\mathrm dx,$$

$$\nabla\Pi=G^TWP+Ru,\qquad \nabla^2\Pi=G^TW\,\mathbb C\,G+R,\qquad R=k_r\big(H^TWH-\tfrac1d L^TWL\big),$$

where $G$ is the FE gradient operator, $W$ the quadrature weights and $\mathbb C=\partial P/\partial F$ the tangent.
(On Q1 pixels the Laplacian of the element is zero, so only the Hessian term acts.) The two scripts differ in the
unknown and the load:

| | `..._mean_strain.py` | `..._dirichlet.py` |
|---|---|---|
| domain | `PeriodicUnitCell` | `Domain(boundaries={'left': 'clamped', 'right': 'clamped'})`, periodic in y, a void frame of one pixel in x |
| unknown | the periodic fluctuation $\tilde u$ | the displacement $u$ |
| deformation gradient | $F=I+\lambda H+\nabla\tilde u$, $H_{10}=-0.4$ | $F=I+\nabla u$ |
| load | the mean shear $\bar F=I+\lambda H$ | the left grip fixed, the right grip moved by $(0,-0.4\lambda L)$ |
| free unknowns | all | all but the grips and the nodes inside the void frame (`fix_void_nodes=True`); gradient and Hessian projected by $Q$ |
| preconditioner | `preconditioners.Green` of $G^TW\,\mathbb C_{\rm solid}G+R$ | `preconditioners.CorrectedGreen` of the solid held by the grips |
| shear force per unit length | $\langle P_{yx}\rangle$ | the reaction of the right grip, the gradient at its nodes |

In the periodic cell the left and right walls of the frame carry the same fluctuation and may bend; the grips hold
them flat, so the body held by the grips is stiffer: at the end of the loading it transmits 2.15 against 1.73
(32 x 32 pixels).

## Walkthrough

1. **Parameters and discretization.** `N = 32` pixels per side (environment variable `N`), Q1 elements
   (`'bilinear_rectangle'`), 80 load increments up to the shear $-0.4$, $k_v=10^{-5}$, $\alpha=10^{-6}$,
   $k_r=\alpha L^2(K+\tfrac43G)$.
2. **Materials.** `contact_test_geometry_2` gives the solid pixels; the others are third medium. The Lamé fields are
   stored per quadrature point for `NeoHookean`. In the Dirichlet script the geometry is evaluated in the coordinates
   of the body, and the void frame gets no material.
3. **Regularization** `regularization(x, out)`: the Hessian operator and its transpose, the Laplacian and its
   transpose, $Rx=k_r(H^TWHx-\tfrac1d L^TWLx)$.
4. **Energy and gradient** `energy_and_gradient(x)`: $F$, $\min\det F$, $\Pi$ and $\nabla\Pi$, all MPI-reduced. An
   inverted element ($\det F\le0$) returns the finite energy $10^{30}$: the trust region rejects the step and
   shrinks. With `np.inf` the ratio of actual to predicted decrease would be `nan`, which is never rejected.
5. **Hessian product** `hessian_product(x, v)`: the algorithmic tangent at $x$ (computed once per $x$, the inner CG
   calls it many times with the same $x$), $(G^TW\mathbb CG+R)v$ with
   `apply_system_matrix_mugrid(..., formulation='finite_strain')`.
6. **Preconditioner.** It is built once and never changes: the trust region is measured in its norm. In the
   Dirichlet script the regularization is left out of it; it is much softer than the solid.
7. **Load increments.** Each increment is one call of
   `solvers_nonlinear.minimize(..., method='tr_newton', hessp=..., precond=...)` (NuMPI's `tr_newton_bounded`, an
   inner Steihaug CG), until $\|\nabla\Pi\|_\infty<10^{-4}$. The start is the last state under the new load. In the
   Dirichlet script it also gets the affine increment of the shear and the new grip values. If the start inverts an
   element, or the solve does not converge, the increment is halved; after a success it grows back.
8. **Figure** (serial): the deformed cell or body at the end and the shear force against the shear, in
   `figures/<script name>/third_medium_contact.png`.

On 32 x 32 pixels the third medium between the sticks is squeezed flat ($\det F\approx10^{-3}$) near a shear of
$-0.44$; beyond it no increment converges. A finer grid or a stronger regularization goes further.

## Variant: `..._net_cdf.py` (NetCDF output for muEye)

Same solver as the mean-shear script (uniform increments), with these differences:
`nnn = 128`, `H_macro[1, 0] = -0.3`, `plot_every = 0`. Solver tolerances are
named constants (`SOLVER_GTOL`, `SOLVER_MAXITER`, `SOLVER_INNER_TOL`), and the run
writes

```
examples/internal_contact/exp_data/Example_2d_third_medium_contact_tr_minimal_net_cdf/Nx=<nnn>Ny=<nnn>/tmc_run.nc
                                                                                         /response.png
```

using `muFFTTO.io_utils.FieldWriter` (`:519`, see [Saving and loading fields](../io.md)):

- **Per-frame fields** (pixel-level, one component axis, `_pixel_field`, `:430`).
  `u_total` $=(\lambda H\cdot X+\tilde u)/h$ in grid-point units, so the muEye warp scale 1 is
  the physical deformation. Also written: `u_fluc_only`, `phase_field`, `detF`, and
  `F_flat` / `P_flat` with component $c=i\,d+j$. $F$ and $P$ are **averaged over quadrature
  points**, which smooths out a single collapsing point (`update_view_fields`, `:470`).
  The raw fluctuation `u_fluc` (physical units) is stored as well, so a frame can be
  loaded back into the discretization with `io_utils.load_fields`.
- **Frame variables** (the increment history, one value per frame): `increment`, `lam`,
  `applied_deformation_gradient` $=I+\lambda H$, `F10`, `P10`, `Pxx`, `min_det_F`, `energy`,
  `nb_outer`, `nb_hessp`, `nb_precond`, `grad_inf`, `converged` (0: the increment did
  not reach `gtol` and is not an equilibrium) and `elapsed_time`.
- **Global attributes**: run parameters (`k_v`, `alpha`, `k_r`, `H_macro`, tolerances,
  `command_line`, ...), the phase legend, and `deformation_gradient = I`. muEye reads
  the cell shape from that attribute once, so the macro deformation is folded into
  `u_total` instead.
- A frame is written every `dump_every = 1` increments (`write_frame`, `:574`) and
  synced to disk, so a killed run leaves a complete file up to its last frame. The last
  increment is always written. With `dump_every > 1` the history is stored only for
  the written increments.

### `read_tmc.py`

```python
from read_tmc import load
r = load('tmc_run.nc')
r.hist['min_det_F']; r.attrs['k_v']; r.frames; r.phase; r.detF(-1); r.bad_increments
r.field('u_fluc', -1)        # [2, 1, x, y] at the last stored frame
```

`TMCRun` reads the file with `io_utils.read_file`: `hist` are the frame variables,
`frames` the increment of each stored frame, and `field(name, frame)` any stored field
on the global grid. It lists increments that did not converge (those are not
equilibria) and gives the static phase field. 
From the command line:

```bash
python examples/internal_contact/read_tmc.py path/to/tmc_run.nc          # summary
python examples/internal_contact/read_tmc.py path/to/tmc_run.nc --plot   # response curves
```


## Summary

| File | Physics | Method | Output |
|---|---|---|---|
| `..._mean_strain.py` | finite-strain neo-Hooke + third medium, HuHu-LuLu, periodic, mean shear | trust-region Newton-CG, Green preconditioner, halved increments | console, figure |
| `..._dirichlet.py` | the same, a body held by two grips | the same on the free dofs, corrected Green | console, figure |
| `..._net_cdf.py` | the mean-shear problem, 128², $H_{10}=-0.3$ | as the mean-shear script, uniform increments | `exp_data/.../tmc_run.nc`, `response.png` |
| `read_tmc.py` | post-processing | `io_utils.read_file` | summary, response plots |

## How to run

```bash
python examples/internal_contact/example_2D_third_medium_contact_mean_strain.py      # about a minute
python examples/internal_contact/example_2D_third_medium_contact_dirichlet.py        # about a minute
mpirun -n 4 python examples/internal_contact/Example_2d_third_medium_contact_tr_minimal_net_cdf.py
```

The solves run under MPI; the figures are drawn in serial runs only. Requirements: a NuMPI whose
`tr_newton_bounded` accepts `precond`; `muGrid` with NetCDF support and `netCDF4` for the NetCDF output and
`read_tmc.py`.
