# Homogenization on adapted grids

Examples: [`examples/grid_adaptation/`](../../examples/grid_adaptation/)

| File | What it shows |
|---|---|
| `example_2D_homogenization_conductivity_transformed_grid.py` | conductivity of a square inclusion on a grid moved by an analytic map |
| `example_2D_homogenization_elasticity_transformed_grid.py` | the same for small-strain elasticity (effective tangent in Voigt notation) |
| `example_2D_adapted_grid_elasticity.py` | a stiff circular inclusion on a regular and on an interface-fitted grid (Zecevic et al., snapping), against a fine regular grid |
| `example_2D_adapted_grid_preconditioners.py` | the five preconditioners (Green, Jacobi, Green-Jacobi, Dual, multigrid) on an interface-fitted grid |

All four solve the periodic cell problem on a grid whose nodes have been moved. The unknowns, the FFT and the
preconditioners stay on the regular grid; the operators pull the physical grid back to it. The same functions are
called on every grid.

Background: [cell problem](../theory.md#1-periodic-homogenization-the-cell-problem),
[FE on a pixel grid](../theory.md#4-finite-element-discretization-on-a-pixel-grid),
[linear solve](../theory.md#5-assembling-and-solving-the-linear-system),
[effective properties](../theory.md#6-effective-homogenized-properties),
[adapted grids](../theory.md#8-adapted-grids).

## What is solved

The physical cell $\Omega_x$ is the image of the regular cell $\Omega_X$ under a periodic map of the grid nodes,

$$x=\varphi(X)=X+d(X),\qquad F=\nabla_X\varphi=I+\nabla_X d,\qquad J=\det F .$$

On $\Omega_x$ the usual cell problem is solved for a periodic fluctuation $\tilde u$ under a macroscopic gradient $E$
(a vector for conductivity, a $2\times 2$ tensor for elasticity), with the physical $E$: $u = E\cdot x + \tilde u$,

$$\nabla_x\cdot\big(C:(E+\nabla_x\tilde u)\big)=0 \quad\text{in } \Omega_x,\qquad \tilde u \text{ periodic}.$$

With $\nabla_x v=\nabla_X v\cdot F^{-1}$ and $\mathrm dx=J\,\mathrm dX$ the operators of the physical grid are those of
the regular grid (gradient $B$, quadrature weights $W$) with three changes,

$$B_x u=(Bu)\cdot F^{-1},\qquad W_x=W J,\qquad B_x^T W_x\,\sigma=B^T W\big[J\,\sigma\cdot F^{-T}\big],$$

so the system matrix is $K u=B_x^T W_x\, C:B_x u$ (symmetrized for `formulation='small_strain'`) and the
right-hand side $f=-B_x^T W_x\, C:E$. The discretization applies these changes itself: `apply_system_matrix_mugrid`,
`get_rhs_mugrid` and `get_homogenized_stress_mugrid` act on the grid of the discretization, regular or adapted. The
effective tensor is the average of the flux (stress) over the physical cell,
$\bar\sigma=\frac{1}{|\Omega_x|}\sum_q w_q J_q\,\sigma_q$, and $|\Omega_x|=|\Omega_X|$ because $d$ is periodic.
Details and the other operators: [theory §8](../theory.md#8-adapted-grids).

## How the grid is moved

The adaptation is separate from the discretization:

```python
discretization = domain.Discretization(cell, nb_of_pixels_global=(32, 32), element_type='linear_triangles',
                                       grid='adapted')                 # a grid that can move; it starts regular
X = discretization.grid.regular_vertex_coordinates()                   # [2, Nx, Ny], the same on every rank
x = X.copy()
x[0] += 0.1 * np.sin(2 * np.pi * X[0]) * np.sin(2 * np.pi * X[1])     # any map: here an analytic one
discretization.grid.set_grid_deformation(x)                            # checks J > 0, computes F^-1 and J
```

The two transformed-grid examples use this analytic map ($a = 0.1$ for conductivity, $0.01$ for elasticity): a test
of the pulled-back operators, not an interface-fitted grid. `example_2D_adapted_grid_elasticity.py` fits the grid to a
circular inclusion with `grid_adaptation.zecevic(disc, geometry)` and `grid_adaptation.snap(...)`, which return the
vertex coordinates and the phase of every pixel for `set_grid_deformation(x, phase=phase)`; the same discretization is
adapted twice.

## Walkthrough: `example_2D_homogenization_conductivity_transformed_grid.py`

1. **Cell, discretization and grid.** A unit cell of 32 × 32 pixels with linear triangles (two quadrature points per
   pixel), `grid='adapted'`, moved by the map above; the script prints the range of $J$.
2. **Material.** Every pixel keeps its material: the matrix ($A = 100\,I$) and a centred square inclusion ($A = I$,
   `microstructure_library.get_geometry('square_inclusion')`). The inclusion is carried along by the grid: the
   physical inclusion is the image of the square under $\varphi$.
3. **Operator and preconditioner.** `K_fun` is `apply_system_matrix_mugrid`; the preconditioner is
   `preconditioners.Green(discretization, np.eye(2))`, the Green operator of the regular grid (it must be the same in
   every pixel for the FFT, so it does not see the grid, and the number of iterations grows with the distortion).
4. **Two cell problems.** For $E=e_1, e_2$: `get_macro_gradient_field_mugrid`, `get_rhs_mugrid`, CG
   (`solvers.conjugate_gradients`, `tol=1e-10`), and `get_homogenized_stress_mugrid` gives column $i$ of
   $A^{\mathrm{eff}}$.
5. **Comparison.** The script also prints the exact $A^{\mathrm{eff}}_{11}=\sigma_m\sqrt{(\sigma_m+3\sigma_i)/
   (3\sigma_m+\sigma_i)}$ of a periodic array of square inclusions (volume fraction 1/4). It holds for the
   undeformed square: with the default amplitude the values differ by the change of geometry, not only by the
   discretization error; with amplitude 0 the operators are those of the regular grid ($F=I$, $J=1$).
6. **Figure** (serial): the material on the grid and $J$, in `figures/<script name>/grid.png`.

The elasticity variant differs in the material (isotropic, inclusion 100 times stiffer than the matrix), the
amplitude $0.01$, `formulation='small_strain'` in the operator, the right-hand side and the homogenized stress, and
four cell problems $E=e_i\otimes e_j$ that fill $\mathbb C^{\mathrm{eff}}$, printed in Voigt notation.

## How to run

```bash
python examples/grid_adaptation/example_2D_homogenization_conductivity_transformed_grid.py
python examples/grid_adaptation/example_2D_homogenization_elasticity_transformed_grid.py
python examples/grid_adaptation/example_2D_adapted_grid_elasticity.py
python examples/grid_adaptation/example_2D_adapted_grid_preconditioners.py      # also with mpirun
```

The solves run under MPI; the figures are drawn in serial runs only and saved in `figures/<script name>/`.
