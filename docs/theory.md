# Theory and numerics of muFFTTO

This page explains the mathematics behind muFFTTO: what PDE the examples solve,
how it is discretized and solved, and how the solver is used inside topology
optimization. It is written for a new PhD student who knows basic continuum
mechanics and finite elements but has not met FFT-accelerated homogenization
before. Each concept is linked to the code that implements it, using function
and attribute names (e.g. `Discretization.apply_gradient_operator_mugrid`) and
file paths (e.g. `muFFTTO/domain.py`). Where the code departs from the textbook
version (sign conventions, which norm CG uses, index order), the text says so.

The per-example walkthroughs in [`docs/examples/`](examples/) link back to the
sections below.

**Contents**

1. [Periodic homogenization: the cell problem](#1-periodic-homogenization-the-cell-problem)
2. [Physical problems: conductivity and small-strain elasticity](#2-physical-problems-conductivity-and-small-strain-elasticity)
3. [Finite-strain elasticity](#3-finite-strain-elasticity)
4. [Finite-element discretization on a pixel grid](#4-finite-element-discretization-on-a-pixel-grid)
5. [Assembling and solving the linear system](#5-assembling-and-solving-the-linear-system)
6. [Effective (homogenized) properties](#6-effective-homogenized-properties)
7. [Topology optimization](#7-topology-optimization)
8. [Adapted grids](#8-adapted-grids)
9. [Bodies with faces: non-periodic boundary conditions](#9-bodies-with-faces-non-periodic-boundary-conditions)
10. [Notation and array conventions](#10-notation-and-array-conventions)
11. [References](#references)

**The pipeline at a glance.** Almost every example follows the same steps:

```
PeriodicUnitCell  ->  Discretization  ->  material field C(x_q)  ->  rhs f = -B^T W C E
      ->  PCG with Green (FFT) preconditioner  ->  fluctuation u~  ->  <sigma> = <C (E + grad u~)>
```

Topology optimization wraps this loop in an outer optimizer and adds an adjoint
solve for each load case. Section 5 gives a runnable sketch of the
pipeline.

---

## 1. Periodic homogenization: the cell problem

### 1.1 Scale separation and the unit cell

Think of a composite whose microstructure has a characteristic length $\ell$,
used in a component of size $L \gg \ell$. Resolving every inclusion in a
simulation of the whole component is far too expensive. *Homogenization*
replaces the heterogeneous material with an equivalent homogeneous one, whose
**effective** (homogenized) properties come from a boundary value problem
posed on one representative piece of the microstructure.

If the microstructure is periodic, or if we simply assume periodicity for a
representative volume, that piece is a **periodic unit cell**
$Y = [0, Y_1] \times \dots \times [0, Y_d]$ with $d \in \{2, 3\}$. In muFFTTO
the cell is a `PeriodicUnitCell` (`muFFTTO/domain.py`):

| attribute | meaning |
|---|---|
| `domain_size` | edge lengths $(Y_1, \dots, Y_d)$ |
| `domain_dimension` | $d$ |
| `domain_volume` | $\lvert Y \rvert = \prod_i Y_i$ |
| `problem_type` | `'conductivity'` (scalar unknown) or `'elasticity'` (vector unknown) |

### 1.2 Macroscopic gradient and periodic fluctuation

Scale separation lets us assume that the macroscopic field is locally affine at
the microscale. The microscopic field $u$ (a temperature or a displacement) is
split into an affine part, driven by a prescribed **macroscopic gradient** $E$,
and a **periodic fluctuation** $\tilde u$:

$$
u(x) = E \cdot x + \tilde u(x), \qquad \tilde u \ \text{is } Y\text{-periodic}.
$$

Its gradient is therefore

$$
\nabla u = E + \nabla \tilde u, \qquad \langle \nabla \tilde u \rangle = 0,
$$

where $\langle \cdot \rangle = \lvert Y\rvert^{-1}\int_Y \cdot \, dx$ is the
volume average. The average of a gradient of a periodic function vanishes, so
$\langle \nabla u\rangle = E$: the prescribed $E$ is exactly the average
microscopic gradient.

In muFFTTO the unknown is always the fluctuation $\tilde u$ (often named
`solution_field`, `displacement_field` or `displacement_fluctuation`). The
macroscopic gradient is stored as a constant quadrature-point field and is
built by `Discretization.get_macro_gradient_field_mugrid(macro_gradient_ij,
macro_gradient_field_ijqxyz)`, which broadcasts a small `[d, d]` (or `[d]` for
conductivity) array to every quadrature point.

### 1.3 Strong and weak form of the cell problem

Write $\sigma(x) = \mathbb C(x) : \nabla u$ for the flux or stress, where
$\mathbb C$ is the material tensor (Section 2). Equilibrium without body
forces, posed on the cell, reads:

$$
\text{find periodic } \tilde u:\quad
-\nabla\cdot\big(\mathbb C(x) : (E + \nabla\tilde u(x))\big) = 0 \quad \text{in } Y .
$$

Periodicity of $\tilde u$ together with anti-periodic tractions replaces the
boundary conditions. The **weak form** is: find $\tilde u \in H^1_{\rm per}(Y)$
such that

$$
\int_Y \nabla v : \mathbb C : \big(E + \nabla \tilde u\big)\,dx = 0
\qquad \forall\, v \in H^1_{\rm per}(Y).
$$

Moving the known part to the right-hand side gives the linear problem

$$
\underbrace{\int_Y \nabla v : \mathbb C : \nabla\tilde u \,dx}_{a(v,\tilde u)}
= \underbrace{-\int_Y \nabla v : \mathbb C : E\,dx}_{\ell(v)} .
$$

The bilinear form $a$ is symmetric and positive semidefinite. Its kernel is
made of the constant fields (constant temperature, or rigid translations).
Section 5.4 explains how the solver deals with this kernel.

### 1.4 Effective tensor

Once $\tilde u$ is known for a given $E$, the **macroscopic flux/stress** is
the volume average

$$
\Sigma = \langle \sigma \rangle = \frac{1}{\lvert Y\rvert}\int_Y \mathbb C : (E + \nabla\tilde u)\,dx .
$$

$\tilde u$ depends linearly on $E$, so $\Sigma = \mathbb C^{\rm eff} : E$ for
an effective tensor $\mathbb C^{\rm eff}$. Two equivalent characterizations
are useful:

* **Stress averaging.** Solve one cell problem per unit load case
  $E = e_k \otimes e_l$ (or $E = e_k$ for conductivity). The average
  $\langle\sigma\rangle$ is then one column of $\mathbb C^{\rm eff}$.
* **Energy equivalence (Hill–Mandel).** Testing the weak form with
  $v = \tilde u$ shows $\langle \nabla \tilde u : \sigma \rangle = 0$, hence
  $$E : \mathbb C^{\rm eff} : E = \langle (E+\nabla\tilde u) : \mathbb C : (E+\nabla\tilde u) \rangle = E : \langle \sigma \rangle .$$

Both are implemented, see [Section 6](#6-effective-homogenized-properties).

---

## 2. Physical problems: conductivity and small-strain elasticity

`PeriodicUnitCell.__init__` fixes the component shapes of the unknown, its
gradient and the material tensor from `problem_type`:

| `problem_type` | unknown $\tilde u$ | `unknown_shape` | gradient | `gradient_shape` | material | `material_data_shape` |
|---|---|---|---|---|---|---|
| `'conductivity'` | temperature $\theta$ (scalar) | `[1]` | $\nabla\theta$ | `[1, d]` | $A_{ij}$ | `[d, d]` |
| `'elasticity'` | displacement $u_i$ (vector) | `[d]` | $\nabla u$ or $\varepsilon$ | `[d, d]` | $C_{ijkl}$ | `[d, d, d, d]` |

The scalar case keeps a leading component axis of size 1 (`[1, d]` rather than
`[d]`). This lets the same code path, the gradient operator plus a material
contraction, serve both problems.

### 2.1 Heat (or electric, or diffusive) conduction

* Unknown: temperature fluctuation $\tilde\theta$; the macroscopic gradient
  $E \in \mathbb R^d$.
* Flux: $q_i = A_{ij}\,(E_j + \partial_j\tilde\theta)$, with $A$ symmetric
  positive definite.
* Code: `Discretization.apply_material_data_conductivity_mugrid` computes
  `g[u, i] <- A[i, j] g[u, j]` in place (the `u` axis is the size-1 component
  axis).

**Sign convention.** The physical Fourier law is $q = -A\nabla\theta$. muFFTTO
drops the minus sign everywhere and calls $A\nabla\theta$ the "flux". This
does not change the effective tensor, but keep it in mind when comparing flux
fields with literature.

### 2.2 Small-strain (linearized) elasticity

* Unknown: displacement fluctuation $\tilde u_i$; macroscopic strain $E_{ij}$.
* Kinematics: $\varepsilon = \mathrm{sym}(\nabla u) = \tfrac12(\nabla u + \nabla u^T)$.
  In code, `Discretization.apply_gradient_operator_symmetrized_mugrid` first
  calls the gradient operator and then sets `g <- (g + g^T)/2`. Any routine
  that takes `formulation='small_strain'` uses this symmetrized gradient. Any
  other value, or `None`, uses the full gradient.
* Hooke's law: $\sigma_{ij} = C_{ijkl}\,\varepsilon_{kl}$. For an isotropic
  material, $C_{ijkl} = \lambda\delta_{ij}\delta_{kl} + \mu(\delta_{ik}\delta_{jl} + \delta_{il}\delta_{jk})$.

Material helpers in `muFFTTO/material_models.py`:

| function | returns |
|---|---|
| `get_bulk_and_shear_modulus(E, poisson)` | $K = E/(3(1-2\nu))$, $G = E/(2(1+\nu))$ (3D formulas) |
| `get_lame_parameters(E, poisson)` | $(\lambda, \mu)$ |
| `get_lame_parameters_from_bulk_and_shear(K, G, dim)` | $\mu=G$, $\lambda = K - \tfrac{2}{\rm dim}G$ |
| `get_elastic_material_tensor(dim, K, mu)` | $K\,\delta\delta + \mu(\delta\delta + \delta\delta - \tfrac23 \delta\delta)$, a full `[d,d,d,d]` array |
| `get_elastic_tensor_from_lame(dim, lam, mu)` | $\lambda\delta\delta + \mu(\dots)$ |
| `LinearElastic(discretization, lam_1qxyz, mu_1qxyz)` | field-based model: `get_stress`, `get_algorithmic_tangent` fill $C(x_q)$ |

> **Careful with 2D.** `get_elastic_material_tensor` always uses the 3D factor
> $2/3$, so in 2D it is plane strain with a 3D bulk modulus.
> `get_lame_parameters_from_bulk_and_shear(K, G, dim=2)` instead treats $K$
> as the 2D bulk modulus $\lambda+\mu$. The same pair $(K, G)$ therefore gives
> *different* $\lambda$ in the two helpers. The small-strain elasticity
> example builds its material with the second helper and its reference
> material for the preconditioner with the first. This affects only the
> preconditioner quality, not the result. It does matter when you compare with
> analytical values.

### 2.3 The index convention of the contraction

All contractions in muFFTTO use the standard double contraction, the last
index pair of the 4th-order tensor with the index pair of the 2nd-order one:

$$
\texttt{ddot42}:\quad \sigma_{ij} = C_{ijkl}\,\varepsilon_{kl},
\qquad q_i = A_{ij}\,g_j .
$$

`Discretization.apply_material_data_*_mugrid`, `tensor_operations` and the
material models all follow this rule, and the finite-strain tangent is stored
as $A_{ijkl} = \partial P_{ij}/\partial F_{kl}$ (Section 3). Where a formula
needs a transpose, the code writes it explicitly:
$(\mathbb C^T)_{ijkl} = C_{klij}$, i.e. $(\mathbb C^T\!:\tau)_{kl} = \tau_{ij}C_{ijkl}$
(contract the *first* index pair), and $(A^T\tau)_i = \tau_j A_{ji}$.

**Required symmetries.** The methods built on these contractions need:

* **major symmetry** $C_{ijkl} = C_{klij}$ (conductivity: $A_{ij} = A_{ji}$).
  Then $K = B^TW\mathbb CB$ is symmetric, which conjugate gradients
  requires, and the adjoint operator $K^T$ equals $K$ (Section 7.3);
* **minor symmetry** $C_{ijkl} = C_{jikl}$ for small strain. Then the stress
  is symmetric, and $B^TW\sigma$ equals the symmetric-gradient form
  $(\mathrm{sym}\circ B)^TW\sigma$ of the weak form (Section 5.1).

These are not silent assumptions: `Discretization.assert_material_symmetry`
checks them wherever material data enters a solve (right-hand side,
homogenized stress and energy, Green reference material, the base and void
tensors of topology optimization, and the Newton tangent). It raises a
`ValueError` on all MPI ranks if a symmetry is violated. The check costs one
pass over the data per solve, not per CG iteration, and can be switched off
with `discretization.check_material_symmetry = False`.

### 2.4 Material data layout per quadrature point

Material properties are **not** stored per pixel but per quadrature point:

* conductivity: `material_data_field_ijqxyz`, `.s` shape `[d, d, q, x, y(, z)]`
* elasticity: `material_data_field_ijklqxyz`, `.s` shape `[d, d, d, d, q, x, y(, z)]`

Allocate the field with `Discretization.get_material_data_size_field_mugrid(name)`.
The examples fill it in one of two ways:

1. Broadcast a constant tensor and scale it by phase masks:
   `C.s[...] = C_1[..., np.newaxis, np.newaxis, np.newaxis]`, then
   `C.s[..., matrix_mask] *= contrast`.
2. Evaluate a constitutive model: `LinearElastic.get_algorithmic_tangent(strain, C)`,
   or `topology_optimization.material_interpolation_simp(rho_q, C, p, C0, C1, dim)`
   for a phase field.

Because data lives at quadrature points, a pixel can hold different materials
at different quadrature points. With `linear_triangles`, for example, the two
triangles of a pixel can differ. The phase field of the topology-optimization
examples is interpolated to the quadrature points with $N$ (Section 4.4)
before the material law is evaluated.

---

## 3. Finite-strain elasticity

### 3.1 Kinematics and stress

At finite strain the unknown is still a periodic displacement fluctuation, and
the macroscopic loading is a prescribed **macroscopic displacement gradient**
$H$:

$$
F = I + H + \nabla_X \tilde u, \qquad
\text{equilibrium: } \nabla_X\cdot P(F) = 0 \text{ in } Y,
$$

with $F$ the deformation gradient and $P$ the **first Piola–Kirchhoff**
stress. In the weak form, $\int_Y \nabla v : P(F)\,dX = 0$ for all periodic
$v$. No symmetrization is applied (`formulation='finite_strain'` means the
full gradient).

### 3.2 Neo-Hookean model

`material_models.NeoHookean` (compressible Simo–Pister form), with
$J = \det F$:

$$
W(F) = \tfrac{\lambda}{2}(\ln J)^2 + \tfrac{\mu}{2}(F:F - d) - \mu\ln J ,\qquad
P = \frac{\partial W}{\partial F} = \lambda \ln J\, F^{-T} + \mu\,(F - F^{-T}).
$$

* `get_energy_density(F, W)`, `get_stress(F, P)` and
  `get_algorithmic_tangent(F, A)` work on quadrature-point fields.
  $\lambda,\mu$ are scalar quadrature fields (`get_quad_field_scalar`).
* The tangent is the consistent linearization
  $\partial P_{ij}/\partial F_{kl} = \lambda F^{-T}_{ij}F^{-T}_{kl} + (\mu - \lambda\ln J)F^{-T}_{il}F^{-T}_{kj} + \mu\,\delta_{ik}\delta_{jl}$,
  stored in this standard order, $A_{ijkl} = \partial P_{ij}/\partial F_{kl}$
  (Section 2.3). It has major symmetry $A_{ijkl} = A_{klij}$.
* For $F \to I$ the model linearizes to `LinearElastic` with the same
  $\lambda,\mu$.

### 3.3 Newton–CG

`solvers_nonlinear.solve_finite_strain_newton_cg(discretization, material, macro_gradient_ij, ninc, ...)`
implements an incremental, inexact Newton–Krylov method:

```
F = I ;  u~ = 0                           # undeformed start
for each load increment:  F += macro_gradient_ij / ninc
    R = -B^T W P(F)                       # compute_residual(): also refreshes the tangent A(F)
    repeat (Newton):
        if ||R|| <= newton_atol: stop     # already in equilibrium (e.g. homogeneous cell)
        solve  K(F) du = R  with PCG       # K(F) = B^T W A(F) B, relative tol cg_tol
        u~ += du ;  F += B du              # full step, no line search
        R  = -B^T W P(F)
    until ||R|| / ||R_0|| < newton_tol (and at least 2 Newton steps)
```

* The linearized operator is `apply_system_matrix_mugrid` with the current
  tangent field as "material". This is the same matrix-free operator as in
  the linear case, with $\mathbb C$ replaced by $\mathbb A = \partial P/\partial F$.
* Preconditioners: `'Green'` (a reference material built once, default the
  symmetric identity $\mathbb I^s$), `'Green_Jacobi'`, or none (Section 5).
* CG is called with `rtol=True`, so each Newton step solves only to a
  *relative* tolerance (inexact Newton).

The finite-strain example scripts in
`examples/homogenization/finite_strain_elasticity/` write out the same loop by
hand. Like the solver, they start from `total_strain_field = I` and add the
increment of $H$, so the field holds $F$ itself.

---

## 4. Finite-element discretization on a pixel grid

### 4.1 Regular periodic grid

`Discretization(cell, nb_of_pixels_global, discretization_type='finite_element', element_type=...)`
splits the cell into $N_1\times\dots\times N_d$ identical pixels (voxels in
3D) of size `pixel_size` $= Y_i/N_i$. Every pixel carries the same reference
element. Because of periodicity, each pixel **owns** only the nodes at its
lower-left corner, plus edge or centre nodes for quadratic elements. Nodes on
the right and top boundaries are periodic images. So:

* a nodal field has local shape `[f, n, x, y(, z)]`, with `n = nb_nodes_per_pixel`;
* a quadrature field has shape `[i, j, q, x, y(, z)]`, with `q = nb_quad_points_per_pixel`.

`discretization_type='Fourier'` is accepted by the constructor, but it does not
set up the field collections or operators. Only the finite-element path is
functional.

### 4.2 Element library

`muFFTTO/discretization_library.py` defines the elements. Each `Element`
factory writes `shape_functions(xi)` in `jax.numpy` and gets first and second
derivatives by automatic differentiation. Every pixel is an affine image of
the reference element with constant Jacobian `jacobian_of_pixel`, so the
operators are computed once for one pixel.

| `element_type` | dim | description | quad. points `q` | nodes/pixel `n` |
|---|---|---|---|---|
| `linear_1D` | 1 | 2-node linear | 1 (midpoint) | 1 |
| `quadratic_1D` | 1 | 3-node quadratic | 3 Gauss | 2 |
| `linear_triangles` | 2 | pixel split into two P1 triangles | 2 (one centroid per triangle) | 1 |
| `linear_triangles_tilled` | 2 | P1 triangles on a sheared (hexagonal) lattice, $J=\begin{pmatrix}h_x & h_x/2\\ 0 & h_y\end{pmatrix}$ | 2 | 1 |
| `bilinear_rectangle` | 2 | Q1 quadrilateral | 4 (2×2 Gauss) | 1 |
| `biquadratic_rectangle` | 2 | Q9 quadrilateral | 9 (3×3 Gauss) | 4 |
| `trilinear_hexahedron` | 3 | Q1 hexahedron | 8 (2×2×2 Gauss) | 1 |
| `trilinear_hexahedron_1Q` | 3 | Q1 hex, one-point (under-)integration | 1 | 1 |

`get_shape_function_gradient_matrix(domain, element_type)` attaches the
element data to the `Discretization`:

* `quadrature_weights` `(q,)`: **physical** weights that already include the
  pixel measure, so $\sum_{q,\text{pixels}} w_q f(x_q) \approx \int_Y f\,dx$.
  For `linear_triangles`, $w_q = h_xh_y/2$.
* `quad_points_coord`, `quad_points_coord_parametric`
* `B_grad_at_pixel_dqnijk` `(d, q, n, 2, 2[, 2])`: the gradient stencil.
  Entry `[d, q, n, i, j, k]` is $\partial N/\partial x_d$ at quadrature point
  `q` for nodal DOF `n` of the pixel at offset `(i, j, k)` ∈ {0,1}^d.
* `N_at_quad_points_dqnijk` `(1, q, n, 2, 2[, 2])`: the interpolation stencil.
* `H_hess_at_pixel_deqnijk`, `L_laplace_at_pixel_eqnijk`: Hessian and
  Laplacian stencils, used by higher-order (Cahn–Hilliard type) problems.

### 4.3 The gradient operator $B$ is a convolution

The discrete gradient at quadrature point $q$ of pixel $\mathbf x$ is

$$
(\nabla u)_{i j}(\mathbf x, q) = \sum_{n}\sum_{\mathbf o \in\{0,1\}^d} B_{j q n \mathbf o}\; u_{i n}(\mathbf x + \mathbf o) .
$$

The same stencil is used in every pixel, so $B$ is a **periodic convolution**.
It is block-circulant and therefore block-diagonalized by the FFT. That is the
key structural fact behind the Green preconditioner (Section 5.4).
`Discretization` wraps the stencils in muGrid `GenericLinearOperator` objects:

| operator | attribute | apply (nodes → quad points) | transpose (quad points → nodes) |
|---|---|---|---|
| gradient $B$ | `gradient_op` | `apply_gradient_operator_mugrid(u_inxyz, grad_u_ijqxyz)` | `apply_gradient_transposed_operator_mugrid(gradient_field_ijqxyz, div_u_fnxyz, apply_weights=True)` = $B^TW\sigma$ |
| sym. gradient | — | `apply_gradient_operator_symmetrized_mugrid` | (same transpose) |
| interpolation $N$ | `interpolation_op` | `apply_N_operator_mugrid(nodal_field_inxyz, quad_field_ijqnxyz)` | `apply_N_transposed_operator_mugrid(quad_field_ijqxyz, nodal_field_inxyz, apply_weights=True)` = $N^TWg$ |
| Hessian | `hessian_op` | `apply_hessian_operator_to_{scalar,vector}_field_mugrid` | `apply_hessian_operator_transposed_to_*` |

**$B^T W$ is the discrete divergence.** For a stress field $\sigma$ at the
quadrature points,

$$
(B^T W\sigma)_{i}^{a} = \sum_{q,\text{pixels}} w_q\,\frac{\partial N^a}{\partial x_j}(x_q)\,\sigma_{ij}(x_q) \approx \int_Y \nabla N^a\cdot \sigma\,dx ,
$$

which is the internal nodal force vector. With `apply_weights=False` it is the
pure transpose $B^T$.

### 4.4 Interpolation $N$: nodal vs. quadrature fields

There are two kinds of fields:

* **Nodal fields** are the unknowns (temperature, displacement), the adjoint
  field, the phase field $\rho$ and right-hand sides. They live on
  `sub_pt='nodal_points'`.
* **Quadrature fields** are gradients, strains, stresses, material data,
  $\det F$, and $\rho$ evaluated at quadrature points. They live on
  `sub_pt='quad_points'`.

$N$ maps nodal values to quadrature-point values,
$u(x_q) = \sum_a N^a(x_q)u^a$. Its weighted transpose $N^TW$ pulls a
quadrature-point density back to the nodes. Topology optimization uses this to
turn $\partial f/\partial\rho(x_q)$ into a nodal sensitivity (chain rule
through the interpolation).

### 4.5 muGrid fields, `.s`/`.sg`, ghost layers

All fields are `muGrid.Field` objects from
`Discretization.field_collection` (real space) or `ffield_collection`
(Fourier space). Factories, one per shape: `get_unknown_size_field`
(`[f, n, x, y]`), `get_gradient_size_field` (`[f, d, q, x, y]`),
`get_hessian_size_field` (`[f, d, d, q, x, y]`), `get_laplacian_size_field`
(`[f, 1, q, x, y]`), `get_material_data_size_field_mugrid`, `get_scalar_field`
(`[1, n, x, y]`), `get_quad_field_scalar` (`[1, 1, q, x, y]`), and
`get_custom_size_nodal_field` / `get_custom_size_quad_field` for any other
components.

* `field.s` is a NumPy view of the locally owned data (no ghosts).
  `field.sg` includes the ghost layers.
* **Fields are registered by name.** A second request with the same name
  returns the *same* field and its old content. muFFTTO relies on this for
  scratch fields (e.g. `'grad_field_temporary'`). It also means two callers
  that use the same name share memory, and a "new" field is zero only the
  first time it is created.
* **Ghost layers.** The stencils reach one pixel into the neighbour. The
  `muGrid.FFTEngine` is created with one ghost layer on each side, and
  `fft.communicate_ghosts(field)` fills it: an MPI halo exchange plus the
  periodic wrap-around. All `*_mugrid` operators call it themselves. The
  user-written `K_fun` wrappers in the examples call it once more on their
  output, which is harmless.

### 4.6 MPI domain decomposition

`muGrid.FFTEngine(nb_domain_grid_pts, communicator, nb_ghosts_left, nb_ghosts_right)`
splits the grid into slabs or pencils across ranks.

* `nb_of_pixels_global` is the global grid size; `nb_of_pixels`
  (= `fft.nb_subdomain_grid_pts`) is the local one.
* `fft.subdomain_locations` gives the offset of the local subdomain.
  `fft.coords` and `fft.icoords` are the fractional and integer coordinates
  of the local pixels.
* Global reductions use `Discretization.mpi_reduction` (NuMPI `Reduction`:
  `.sum`, `.max`) or `communicator.sum(...)`. The CG solvers reduce every dot
  product, so all ranks follow the same control flow.
* FFTs (`fft.fft`, `fft.ifft`) are parallel and unnormalized. Multiply by
  `fft.normalisation` $=1/N_{\rm total}$ after a forward–inverse pair.

---

## 5. Assembling and solving the linear system

### 5.1 The discrete system

Insert the finite-element approximation into the weak form of Section 1.3.
Let $W$ be the diagonal matrix of quadrature weights and $\mathbb C$ the block
diagonal of material tensors at the quadrature points. Then

$$
\boxed{\;K\,\tilde u = f,\qquad K = B^T W \mathbb C B,\qquad f = -B^T W \mathbb C\,E\;}
$$

For small strain the strain is $\mathrm{sym}(B\tilde u)$. The weak form tests
with $\mathrm{sym}(\nabla v)$, and since
$\mathrm{sym}(\nabla v):\sigma = \nabla v:\mathrm{sym}(\sigma)$, the code's
$B^TW\sigma$ is exact when $\sigma$ is symmetric. That holds for $\mathbb C$
with minor symmetry, which is checked (Section 2.3).

| quantity | code |
|---|---|
| $E$ at quadrature points | `get_macro_gradient_field_mugrid(macro_gradient_ij, macro_gradient_field_ijqxyz)` |
| $f = -B^TW\mathbb C E$ | `get_rhs_mugrid(material_data_field_ijklqxyz, macro_gradient_field_ijqxyz, rhs_inxyz)` |
| $K x$ | `apply_system_matrix_mugrid(material_data_field, input_field_inxyz, output_field_inxyz, formulation=None)` |
| nonlinear residual $-B^TW\sigma(\nabla u)$ | `get_rhs_explicit_stress_mugrid(stress_function, gradient_field_ijqxyz, rhs_inxyz)` |
| $K x$ with a constitutive callable | `apply_system_matrix_mugrid_explicit_stress(constitutive, input_field_inxyz, output_field_inxyz)` |
| dense $K$ (debugging, tiny grids, 1 rank) | `sparse_assembly.dense_system_matrix(discretization, material, formulation)` |

### 5.2 Matrix-free operator

$K$ is never assembled. `apply_system_matrix_mugrid` performs three steps:

1. `g = B u` (or `sym(B u)`): gradient at the quadrature points, one stencil
   pass.
2. `g <- C : g`: a pointwise contraction (`apply_material_data_mugrid`).
3. `out = B^T W g`: the transposed stencil with weights.

The cost is $\mathcal O(N)$ per application and the memory is a few
quadrature fields. The material can be a full field or a single tensor
`[d,d]`/`[d,d,d,d]`. A single tensor is how the reference operator of the
Green preconditioner is built.

### 5.3 Preconditioned conjugate gradients

$K$ is symmetric positive (semi)definite, so the solver of choice is
**preconditioned CG** (Hestenes–Stiefel; Saad, Alg. 9.1):

```
r0 = b - A x0;  z0 = M^{-1} r0;  p0 = z0
alpha_k = (r_k, z_k) / (p_k, A p_k)
x_{k+1} = x_k + alpha_k p_k
r_{k+1} = r_k - alpha_k A p_k          # recursive residual, no extra A-apply
z_{k+1} = M^{-1} r_{k+1}
beta_k  = (r_{k+1}, z_{k+1}) / (r_k, z_k)
p_{k+1} = z_{k+1} + beta_k p_k
```

muFFTTO has **one** CG, and every library solve uses it:

* **`muFFTTO.solvers.conjugate_gradients(comm, fc, hessp, b, x, P, tol=1e-6, d_min=10, tau=0.25, maxiter=10000, callback=None, stopping_rule=None)`**
  * `hessp(x, Ax)` and `P(r, z)` are in-place callables on muGrid fields; dot products are muGrid `linalg.vecdot`
    (interior, ghosts excluded) summed with `comm.sum`.
  * **Stopping test: the energy error.** With $\Delta_j = \alpha_j (r_j, z_j) = \lVert x_{j+1}-x_j\rVert_K^2$ the
    Hestenes–Stiefel sum $\sum_{j=l}^{k}\Delta_j$ is a lower estimate of $\lVert x - x_l\rVert_K^2$; its delay
    $k-l$ is chosen adaptively (Meurant, Papež, Tichý 2021: accepted when $S\,\Delta_k / \sum_{j=l}^{k-1}\Delta_j \le \tau$,
    `findS`), with the minimum `d_min` (`solvers.EnergyErrorEstimate`). CG stops when the estimate is below
    $\texttt{tol}^2\,\lVert x_0\rVert_K^2$ (warm start) or $\texttt{tol}^2$ times the estimate of the initial error
    (cold start). The energy norm does not depend on the preconditioner, so iteration counts are comparable.
  * It also stops when $(r,z)$ reaches machine precision ($\varepsilon^2 (r_0,z_0)$): small problems get there
    before the delayed estimate comes in.
  * Returns `(x, info)`, `info = {'iterations', 'converged', 'estimate', 'estimator'}`.
  * `callback(it, x, r, p, z, estimate)` receives `.s` arrays, for the start (`it = 0`) and every iteration.
  * `stopping_rule(iteration, x, alpha, rz)` replaces the energy test, e.g.
    `muFFTTO.error_bounds.TotalErrorStoppingRule` (algebraic error a fraction of a guaranteed total-error bound).
  * It raises `RuntimeError` if $(p,Kp)\le 0$. Periodic problems are singular: the preconditioner must map into the
    mean-free fields (the Green preconditioners do).
* A residual-based PCG is muGrid's own **`muGrid.Solvers.conjugate_gradients(comm, fc, b, x, hessp, prec, rtol, atol, maxiter, callback)`**.

**Block CG.** `solvers.dr_pbcg_mugrid(comm, fc, hessp, b_list, x_list, P, tol, rtol)`
solves all $m$ load cases at once with a shared block Krylov space (DR-PBCG,
Meurant–Tichý). The residual block is kept as a thin QR factor and the method
stops on its Frobenius norm. `examples/homogenization/conductivity/*_block_CG.py`
use it for the $d$ conductivity load cases.

### 5.4 Green (FFT, reference-material) preconditioner

Pick a homogeneous **reference material** $\mathbb C^{\rm ref}$. The reference
stiffness $K^{\rm ref} = B^TW\mathbb C^{\rm ref}B$ uses the same stencil in
every pixel, so it is block-circulant. The DFT $\mathcal F$
block-diagonalizes it:

$$
K^{\rm ref} = \mathcal F^{-1}\,\hat K^{\rm ref}(\xi)\,\mathcal F ,
$$

where $\hat K^{\rm ref}(\xi)$ is a small dense $(f n)\times(f n)$ matrix for
every wave vector $\xi$: $f$ components times $n$ nodes per pixel, e.g.
$2\times 2$ for 2D elasticity with linear elements. The preconditioner is

$$
M^{-1} = \mathcal F^{-1}\,\big[\hat K^{\rm ref}(\xi)\big]^{-1}\,\mathcal F ,
$$

whose cost is two FFTs and a batch of tiny matrix-vector products. This is
the *discretization-consistent* Green operator of Ladecký et al. (2023) and
Leute et al. (2022). It is not the continuous Moulinec–Suquet $\Gamma^0$
operator, and the consistency is what removes ringing artifacts. Their
analysis shows that the spectrum of $M^{-1}K$ is bounded by the extreme
eigenvalues of $\mathbb C(x)$ relative to $\mathbb C^{\rm ref}$. The number of
CG iterations is therefore independent of the grid size and depends only on
the phase contrast.

The code (`muFFTTO.preconditioners`, every preconditioner a callable `P(r, z)`):

* `preconditioners.Green(discretization, reference_material, formulation=None, name='green', invert_zero_mode=False, operator=None)`.
  One node per pixel: muGrid's `BlockFourierPreconditioner` from
  `muGrid.Preconditioners.make_reference_stiffness_preconditioner`, assembled from the impulse response of
  muFFTTO's $K^{\rm ref}$ (any element and formulation). Several nodes per pixel, or a regular reference
  (`invert_zero_mode`, e.g. the damage operator with its mass term, given as `operator`): muFFTTO's block inverse,
  `preconditioners.green_symbol` + `preconditioners.apply_green_symbol`, which apply $K^{\rm ref}$ to a
  unit impulse at DOF `(f, n)` of the origin pixel, FFT the response and invert each block.
* `preconditioners.Jacobi`, `preconditioners.GreenJacobi` ($D^{-1/2} G D^{-1/2}$, muGrid's
  `GreenJacobiPreconditioner`; reference $2\mu\,\mathbb I_{\rm sym}$, `preconditioners.isotropic_identity`) with
  `update(material)` for a new material; void entries ($K_{ii}=0$) count as 1.
* `preconditioners.Dual(discretization, C_ref, material, formulation)`: $G\,K(\mathbb C^{\rm ref}\mathbb C^{-1}\mathbb C^{\rm ref})\,G$
  with $\mathbb C^{\rm ref}$ the stiff (solid) tangent; for a `ScaledMaterial` $s(x)\,\mathbb C^{\rm ref}$ the dual
  material $\mathbb C^{\rm ref}/s$ follows the scale field without an update (`preconditioners.dual_material`, Mandel
  inverse for full fields in 2D and 3D). On adapted grids see §8.5.
* **Zero frequency.** $\hat K^{\rm ref}(0)$ is singular because constants
  form the kernel. With one node per pixel its block is left un-inverted, and
  it is numerically zero because the stencil sums to zero. The
  preconditioner therefore **annihilates the mean**. The right-hand side has
  zero mean too, since $\sum_a\nabla N^a = 0$. Starting from $x_0=0$, every
  CG iterate stays in the zero-mean subspace, which fixes the free
  translation. With several nodes per pixel (Q9) the zero block is singular
  but not zero, and the code uses its pseudo-inverse.
* **Choice of $\mathbb C^{\rm ref}$.** The examples use the matrix or solid
  phase (e.g. `elastic_C_0` or `conductivity_C_0`). The finite-strain solver
  defaults to $\mathbb I^s$. A reference far from the actual phases costs
  iterations but never changes the converged solution.

### 5.5 Jacobi and Green–Jacobi preconditioners

* `preconditioners.jacobi_inverse_sqrt(discretization, material, formulation=None)`
  returns the field `'jacobi_inverse_sqrt'` holding $D^{-1/2}$, where
  $D = \mathrm{diag}(K)$. It never assembles $K$. Instead it applies
  $K$ to **Dirac combs**: ones on every second pixel in each direction, for
  one component at a time. Linear-element stencils reach only one pixel
  away, so the response at the comb points equals $K_{ii}$. This takes
  $f\cdot 2^d$ operator applications ($f\cdot n\cdot 2^d$ with $n$ nodes per
  pixel, e.g. Q2) and needs even grid sizes. Zero diagonal entries (pure void) are replaced by
  `zero_threshold`.
* Jacobi alone: `Px = D^{-1/2} * D^{-1/2} * x` (see `M_fun_Jacobi` in the
  TO examples).
* **Green–Jacobi**: $M^{-1} = D^{-1/2}\,G\,D^{-1/2}$, with $G$ the Green
  preconditioner, which keeps it symmetric. The diagonal scaling handles
  local stiffness variations, for example SIMP void regions with stiffness
  $10^{-5}$, that a single reference material cannot capture. It is the
  default in the topology-optimization examples
  (`preconditioner_type = "Green_Jacobi"`) and an option in
  `solve_finite_strain_newton_cg`; `muFFTTO.preconditioners.GreenJacobi` builds it from a material.

### 5.6 Pipeline sketch

The sketch below uses only functions whose signatures were checked against
the code:

```python
import numpy as np
from muFFTTO import domain, geometry, material_models, preconditioners, solvers

# 1. cell + discretization
cell = domain.PeriodicUnitCell(domain_size=[1, 1], problem_type='elasticity')
disc = domain.Discretization(cell=cell, nb_of_pixels_global=(64, 64),
                             discretization_type='finite_element',
                             element_type='linear_triangles')
dim = disc.domain_dimension

# 2. material field C(x_q), shape [d,d,d,d,q,x,y]
K, G = material_models.get_bulk_and_shear_modulus(E=1.0, poisson=0.2)
C_1 = material_models.get_elastic_material_tensor(dim=dim, K=K, mu=G)
geom = geometry.get('square_inclusion', disc.fft.coords)  # local pixels only (MPI)
C = disc.get_material_data_size_field_mugrid(name='C')
C.s[...] = C_1[..., np.newaxis, np.newaxis, np.newaxis]
C.s[..., geom > 0] *= 100.0                       # stiff matrix, soft inclusion

# 3. operator K and Green preconditioner M^{-1}
def K_fun(x, Ax):
    disc.apply_system_matrix_mugrid(material_data_field=C, input_field_inxyz=x,
                                    output_field_inxyz=Ax, formulation='small_strain')

M = preconditioners.Green(disc, C_1)              # (K_ref)^-1, block-diagonal in Fourier space

# 4. one cell problem per unit load case -> columns of C_eff
E_field = disc.get_gradient_size_field(name='E')
rhs = disc.get_unknown_size_field(name='rhs')
u = disc.get_unknown_size_field(name='u')
C_eff = np.zeros(4 * [dim])
for k in range(dim):
    for l in range(dim):
        E = np.zeros([dim, dim]); E[k, l] = 1.0
        disc.get_macro_gradient_field_mugrid(macro_gradient_ij=E,
                                             macro_gradient_field_ijqxyz=E_field)
        disc.get_rhs_mugrid(material_data_field_ijklqxyz=C,
                            macro_gradient_field_ijqxyz=E_field, rhs_inxyz=rhs)
        u.s.fill(0)
        solvers.conjugate_gradients(comm=disc.communicator, fc=disc.field_collection,
                                    hessp=K_fun, b=rhs, x=u, P=M.apply, tol=1e-6, maxiter=1000)
        C_eff[k, l] = disc.get_homogenized_stress_mugrid(
            material_data_field_ijklqxyz=C, displacement_field_inxyz=u,
            macro_gradient_field_ijqxyz=E_field, formulation='small_strain')

print(material_models.compute_Voigt_notation_4order(C_eff))
```

For conductivity, use `problem_type='conductivity'`, a `[d, d]` tensor, a
macro gradient `E` of shape `[d]` (a single loop over `k`), and
`formulation=None`. `get_homogenized_stress_mugrid` then returns a `[1, d]`
flux.

---

## 6. Effective (homogenized) properties

### 6.1 Stress / flux averaging

`Discretization.get_homogenized_stress_mugrid(material_data_field_ijklqxyz, displacement_field_inxyz, macro_gradient_field_ijqxyz, formulation=None)`
computes

$$
\Sigma = \frac{1}{\lvert Y\rvert}\sum_{\text{pixels}}\sum_q w_q\,\mathbb C(x_q):\big(E + B\tilde u\big)(x_q),
$$

reduced over all MPI ranks. It returns `[d, d]` for elasticity and `[1, d]`
for conductivity. Remember `formulation='small_strain'` for elasticity. The
fluctuation term matters, so the gradient must be the same one used in the
solve. Related helpers:

* `get_stress_field_mugrid` and `get_flux_field_mugrid` return the local
  fields $\sigma(x_q)$.
* `integrate_over_cell(stress_field)` gives $\sum w_q\sigma$ without
  dividing by $\lvert Y\rvert$ (a field or an array; the argument is not
  changed).
* `get_homogenized_stress_mugrid_explicit_stress(constitutive, ...)` handles
  nonlinear constitutive callables.

### 6.2 Energy

`get_homogenized_energy_mugrid(...)` returns
$\langle (E+\nabla\tilde u) : \mathbb C : (E+\nabla\tilde u)\rangle = E:\mathbb C^{\rm eff}:E$.
This value is *quadratic* in $\tilde u$, while the stress average is linear.
The two agree, $E:\Sigma$, only when the discrete equilibrium holds, i.e. at
the exact discrete solution or at a CG iterate started from $x_0 = 0$.
Comparing them is a cheap sanity check on solver accuracy.

### 6.3 Assembling $\mathbb C^{\rm eff}$ from load cases

For each unit load $E = e_k\otimes e_l$ the homogenized stress is
$\Sigma_{ij} = C^{\rm eff}_{ijkl}$, i.e. the column
`C_eff[:, :, k, l]`. The examples store exactly that,
`homogenized_C_ijkl[:, :, k, l] = Σ`, and for conductivity
`homogenized_A_ij[:, k] = Σ` (the flux for $E = e_k$ is the column
$A^{\rm eff}_{ik}$).

The non-symmetric load case $e_0\otimes e_1$ needs no symmetrization, because
$\mathbb C:E = \mathbb C:\mathrm{sym}E$. A $d=2$ elasticity cell
therefore takes 4 solves, or 3 if you exploit symmetry; the TO examples use
the 3 loads $e_0\otimes e_0$, $e_1\otimes e_1$ and
$\tfrac12(e_0\otimes e_1+e_1\otimes e_0)$.

### 6.4 Voigt notation

`material_models.compute_Voigt_notation_4order(C_ijkl)` maps the index pairs

* 2D: $(00, 11, 01)$
* 3D: $(00, 11, 22, 12, 02, 01)$

with **no** factors of 2 or $\sqrt2$. This is the standard Voigt stiffness
matrix, which acts on engineering shear strains $\gamma = 2\varepsilon_{ij}$;
it is not Mandel notation. `compute_Voigt_notation_2order` and
`compute_Voigt_notation` handle second-order tensors.

---

## 7. Topology optimization

The goal is to find a periodic microstructure whose homogenized tensor matches
a target, for example an auxetic material with $\nu^{\rm eff}<0$. Material
lives in `muFFTTO/topology_optimization.py` (elasticity) and
`muFFTTO/topology_optimization_conductivity.py` (conductivity).

### 7.1 Design variable and material interpolation

The design variable is a **nodal phase field** $\rho\in[0,1]$
(`phase_field_1nxyz`, shape `[1, n, x, y]`), where 0 is void and 1 is solid.
It is interpolated to the quadrature points with $N$
(`apply_N_operator_mugrid`). The material follows **SIMP**:

$$
\mathbb C(\rho) = (\mathbb C_1 - \mathbb C_0)\,\rho^p + \mathbb C_0,\qquad
\frac{\partial\mathbb C}{\partial\rho} = p\,\rho^{p-1}(\mathbb C_1-\mathbb C_0),
$$

with `material_interpolation_simp` and `dmaterial_interpolation_simp`. The
examples write the same formula inline. They use $p=2$ and a void stiffness
$\mathbb C_0 = 10^{-s}\mathbb C_1$ (`soft_phase_exponent` $s$ = 5 in 2D
elasticity, 4 in conductivity, 3 in 3D), so that $K$ stays positive
definite. Naming caveat: in the module docstrings $\mathbb C_1$ is the solid,
while in the examples the solid is called `elastic_C_0` and the void
`elastic_C_void`.

### 7.2 Objective

For load cases $E^{(m)}$, $m=1..M$, with targets
$\Sigma_t^{(m)} = \mathbb C^{\rm target}:E^{(m)}$, the objective is

$$
f(\rho) = \frac{w}{M}\sum_{m} \underbrace{\frac{\lVert\Sigma_t^{(m)} - \Sigma_h^{(m)}(\rho)\rVert^2}{\lVert\Sigma_t^{(m)}\rVert^2}}_{f_\sigma^{(m)}}
\;+\; \eta\int_Y\lvert\nabla\rho\rvert^2dx \;+\; \frac{c_{dw}}{\eta}\int_Y \rho^2(1-\rho)^2dx .
$$

* **Stress-equivalence term**:
  `compute_stress_equivalence_potential(actual_stress_ij, target_stress_ij)`,
  equivalently `objective_function_stress_equivalence`. An energy variant,
  `compute_elastic_energy_equivalence_potential`, contracts with a "left"
  strain $E_L$ instead.
* **Conductivity**:
  `topology_optimization_conductivity.compute_flux_equivalence_potential`,
  with fluxes $q_t = A^{\rm target}E$.
* **Phase-field regularization** (Modica–Mortola / Cahn–Hilliard type):
  `objective_function_phase_field(discretization, phase_field_1nxyz, eta, double_well_depth)`.
  * The gradient term is `compute_gradient_of_phase_field_potential`,
    $= \rho^TB^TWB\rho$.
  * The double well uses **nodal (lumped) quadrature**
    (`compute_double_well_potential_nodal`,
    $\lvert Y\rvert/N\sum_a\rho_a^2(1-\rho_a)^2$). An exact P1 variant,
    `compute_double_well_potential_analytical`, sits behind a hard-coded
    switch.
  * $\eta$ sets the diffuse-interface width (the examples use one pixel
    size), and the double well pushes $\rho$ toward 0 or 1.

The examples use $w=5$ for elasticity. They also add the adjoint term
$\lambda^Tg$ (`adjoint_energies`) to $f$. It vanishes at equilibrium and only
reports how accurately the state was solved.

### 7.3 Adjoint sensitivity

The state equation is $g(\tilde u,\rho) = B^TW\,\mathbb C(\rho):(E + B\tilde u) = 0$.
With the Lagrangian $\mathcal L = f + \lambda^Tg$, requiring stationarity in
$\tilde u$ gives the **adjoint problem**

$$
K(\rho)^T\,\lambda = -\frac{\partial f}{\partial\tilde u},\qquad
-\frac{\partial f_\sigma}{\partial \tilde u} = \frac{2}{\lvert Y\rvert\,\lVert\Sigma_t\rVert^2}\,B^TW\,\big(\mathbb C(\rho)^T:(\Sigma_t-\Sigma_h)\big),
$$

with $(\mathbb C^T:\Delta)_{kl} = \Delta_{ij}C_{ijkl}$; the code evaluates
exactly this (`np.einsum('ij,ijkl...->kl...')`, and $\Delta_j A_{ji}$ for
conductivity). Because $\mathbb C_1$ and $\mathbb C_0$ are checked for major
symmetry, $\mathbb C(\rho)$ and $K$ are symmetric, so $K^T = K$ and the adjoint
reuses the operator, preconditioner and PCG of the state problem. Each load case needs one extra solve, and the previous
$\lambda$ is a warm start. The total derivative is

$$
\frac{df}{d\rho} = \underbrace{\frac{\partial f}{\partial\rho}\Big|_{\tilde u}}_{\text{explicit}}
+ \underbrace{N^TW\Big[(B\lambda) : \frac{\partial\mathbb C}{\partial\rho} : (E + B\tilde u)\Big]}_{\lambda^T\,\partial g/\partial\rho},
$$

with the explicit part

$$
\frac{\partial f_\sigma}{\partial\rho_a}\Big|_{\tilde u} = -\frac{2}{\lvert Y\rvert\lVert\Sigma_t\rVert^2}\int_Y(\Sigma_t-\Sigma_h):\frac{\partial\mathbb C}{\partial\rho}:(E+\nabla^s\tilde u)\,N_a\,dx .
$$

| step | elasticity | conductivity |
|---|---|---|
| explicit + adjoint solve + adjoint term, per load case | `sensitivity_stress_and_adjoint_FE_NEW(...)` | `sensitivity_flux_and_adjoint(...)` |
| explicit part | `partial_derivative_of_objective_function_stress_equivalence_wrt_phase_field_FE` | `partial_derivative_of_objective_function_flux_equivalence_wrt_phase_field` |
| $\lambda^T\partial g/\partial\rho$ | `partial_derivative_of_adjoint_potential_wrt_phase_field_FE` | `partial_derivative_of_adjoint_potential_wrt_phase_field` |
| regularization: $2\eta B^TWB\rho + \tfrac{c_{dw}}{\eta}\tfrac{\lvert Y\rvert}{N}(2\rho-6\rho^2+4\rho^3)$ | `sensitivity_phase_field_term_FE_NEW` | (re-exported from the elasticity module) |

The `sensitivity_*` functions take `preconditioner_fun` and
`system_matrix_fun`, the same `M_fun`/`K_fun` used for the state, plus
`cg_tol` (relative energy error, default 1e-6) and `cg_delay` (minimal delay, default 10) keyword arguments.

### 7.4 Optimizer

The examples (`examples/topology_optimization/example_2D_elasticity_TO.py`,
`example_2D_conductivity_TO.py` and `example_3D_elasticity_TO.py`) minimize
$f$ with **`NuMPI.Optimization.l_bfgs_bounded`**. This is an MPI-parallel,
bound-constrained L-BFGS with Armijo backtracking, run with box bounds
$0\le\rho\le1$ and called with `jac=True`, so the objective returns
`(f, df/drho)`. It is similar in spirit to scipy's L-BFGS-B (Byrd et al.).
The objective function, per call:

1. Interpolate $\rho\to\rho(x_q)$ and build $\mathbb C(\rho)$.
2. Compute the phase-field energy and its gradient.
3. Build the Jacobi diagonal for the current $\mathbb C(\rho)$.
4. For each load case: state solve, $\Sigma_h$, $f_\sigma$, then the adjoint
   solve and the sensitivity.
5. Sum everything up.

An `Optimization.LinearConstraint` object is created in the elasticity
example but never passed to the optimizer. A first-order alternative,
`solvers.adam` with `update_parameters_with_adam` (Kingma–Ba), exists in
`muFFTTO/solvers.py`; the listed examples do not use it.

After optimization the examples re-solve the cell problems with the final
$\rho$ and print the obtained and target $\mathbb C^{\rm eff}$ in Voigt
notation.

### 7.5 Alternative regularization: density filter and Heaviside projection

`muFFTTO/density_filter.py` provides the classical density-based alternative
to the phase-field term of §7.2 (Lazarov & Sigmund 2011; Wang, Lazarov &
Sigmund 2011). The optimizer works on a nodal **design** field $\rho$. The
material model sees the **physical** density

$$
\bar\rho = H_\beta(\tilde\rho),\qquad \tilde\rho = F\rho ,
$$

and no phase-field term is added to the objective.

* **Helmholtz filter** `HelmholtzFilter(discretization, radius)`: $\tilde\rho$
  solves $-r^2\Delta\tilde\rho + \tilde\rho = \rho$ on the periodic cell, with
  $r = R/(2\sqrt3)$ for a filter radius $R$. It is discretized with the
  periodic second-order finite-difference Laplacian $L$ on the nodes (in 2D
  the 5-point stencil, the same as the linear-triangle stiffness matrix with
  lumped mass). $L$ is diagonal in Fourier space, so the filter is applied
  exactly by FFT:
  $$
  \hat{\tilde\rho}(k) = \frac{\hat\rho(k)}{1 + r^2\lambda(k)},\qquad
  \lambda(k) = \sum_d \frac{4\sin^2(\pi k_d)}{h_d^2}
  $$
  ($k_d$ in cycles per grid point). The filter preserves the mean and
  constants, maps $[0,1]$ into $[0,1]$ (the inverse of an M-matrix with unit
  row sums), and is symmetric, so $F^T = F$. Features thinner than about $R$
  are smeared out, which makes $R$ the minimum member size.
* **Heaviside projection** `heaviside_projection(x, beta, threshold)`:
  $$
  H_\beta(x) = \frac{\tanh(\beta\eta) + \tanh(\beta(x-\eta))}{\tanh(\beta\eta) + \tanh(\beta(1-\eta))}.
  $$
  It fixes 0 and 1, is monotone, is the identity for $\beta\to0$ (exactly at
  $\beta = 0$) and a step at $\eta$ for $\beta\to\infty$.
  `heaviside_projection_derivative` gives $H_\beta'$.
* **Chain rule** `FilterAndProjection(discretization, radius, beta, threshold)`:
  `forward(rho)` returns $\bar\rho$, and `backward(df/drho_bar)` returns
  $$
  \frac{df}{d\rho} = F^T\Big[H_\beta'(F\rho)\odot\frac{df}{d\bar\rho}\Big],
  $$
  where $df/d\bar\rho$ is what the sensitivities of §7.3 compute when they are
  given $\bar\rho$ as `phase_field_1nxyz`.
* **Continuation:** $\beta$ is raised in stages (e.g. 1, 2, 4, …, 32). The
  optimizer is restarted from the previous design at every stage, because the
  objective changes with $\beta$.
* **Robust formulation** `RobustFilterAndProjection(discretization, radius, beta, thresholds=(0.75, 0.5, 0.25))`
  (Wang, Lazarov & Sigmund 2011): the same filtered field is projected with
  three thresholds, giving an eroded, an intermediate and a dilated design
  ($\bar\rho_e\le\bar\rho_i\le\bar\rho_d$ pointwise). The objective is
  evaluated on all three, and `backward(gradients, weights)` returns
  $F^T\sum_j w_j H'_{\beta,\eta_j}(F\rho)\odot g_j$. A solid member thinner
  than the length scale set by $R$ and the threshold gap vanishes in the
  eroded design, and a thin void closes in the dilated one. Requiring all
  three designs to perform therefore enforces a minimum size of both solid
  and void features in the intermediate (blueprint) design. The plain filter
  with projection does not guarantee this at large $\beta$, where one-pixel
  hinges can reappear.
* **Grey measure:** `measure_of_non_discreteness` computes
  $M_{nd} = \tfrac4N\sum\bar\rho(1-\bar\rho)$, which is 0 for a 0/1 design
  (Sigmund 2007).

All functions work on nodal scalar fields with one node per pixel, in 2D and
3D. They are MPI-parallel through the distributed FFT of the discretization.
The tests in `test/test_density_filter.py` cover:

* Fourier modes and a direct sparse solve of $(I + r^2L)\tilde\rho = \rho$;
* constants, mean, symmetry and bounds;
* the projection and its derivative;
* the chain rule, by finite differences, also for the robust formulation;
* the robust ordering, and the removal of a one-pixel bar by the eroded design;
* `mpirun -n 1` vs `-n 2`.

The example
[`examples/topology_optimization_bowtie/`](../examples/topology_optimization_bowtie/)
switches between the two regularizations with `--regularization`.

---

## 8. Adapted grids

### 8.1 Why

On a regular pixel grid a curved interface becomes a staircase. Quadrature
points on the wrong side of the true interface cause local stress and flux
errors and slow, oscillating convergence of $\mathbb C^{\rm eff}$.
*Conformal* grid adaptation (Zecevic, Lebensohn & Capolungo) moves the grid
nodes so that element edges follow the interface. It keeps the topology,
periodicity and number of nodes of the regular grid unchanged, so the FFT
machinery still applies.

### 8.2 Pull-back to the regular grid

Let $X$ be the regular reference grid and $x=\varphi(X) = X + d(X)$ the
adapted grid, where $d$ is a periodic displacement of the grid nodes. At every
quadrature point

$$
F = \frac{\partial x}{\partial X} = I + \nabla_X d , \qquad J = \det F ,
$$

and the change of variables $\nabla_x v = \nabla_X v\cdot F^{-1}$,
$dx = J\,dX$ turns the weak form on the adapted grid into one on the regular
grid:

$$
\int_{Y}\big(\nabla_X v\,F^{-1}\big) : \mathbb C : \mathrm{sym}\big(E+\nabla_X\tilde u\,F^{-1}\big)\,J\,dX = 0 .
$$

The operators of the adapted grid are therefore those of the regular grid
(gradient $B$, quadrature weights $W$) with three changes:

| | regular grid | adapted grid |
|---|---|---|
| gradient | $B u$ | $B_x u = (B u)\,F^{-1}$ |
| quadrature weights | $W$ | $W_x = W\,J$ |
| weak divergence | $B^T W \sigma$ | $B_x^T W_x \sigma = B^T W\,[J\,\sigma\,F^{-T}]$ |

so that

$$
K u = B_x^T W_x\, \mathbb C\, B_x u = B^T W\big[J\,\big(\mathbb C : \mathrm{sym}(B u\,F^{-1})\big)\,F^{-T}\big] .
$$

Equivalently, $K$ is the matrix of the regular grid with the pulled-back
tangent

$$
\tilde{\mathbb C}_{iJkL} = J\,F^{-1}_{Jj}\,\mathbb C_{ijkl}\,F^{-1}_{Ll}
\qquad(\text{conductivity: } \tilde A = J\,F^{-1} A\,F^{-T}),
$$

a spatially varying, major-symmetric material without the minor symmetries.
Finite strain is pulled back in the same way: the first Piola-Kirchhoff
stress $P$ is a flux like $\sigma$, and $F_u = I + E + B_x\tilde u$.

### 8.3 In the code: `grid='adapted'` and `set_grid_deformation`

The adaptation is separate from the discretization. A discretization created
with `grid='adapted'` starts as the regular grid ($F = I$, $J = 1$);
`grid.set_grid_deformation(x, phase=None)` moves its vertices to `x`
(`[dim, nx, ny(, nz)]`, the vertices of the local pixels: the vertex of pixel
$(i, j)$ is its lower-left corner, at $X = (i h_x, j h_y)$ on the regular
grid, `grid.regular_vertex_coordinates()`), computes $F^{-1}$ and $J$ at the
quadrature points with the element's own gradient operator, and checks
$J > 0$ (an invalid grid raises and leaves the grid unchanged). It can be
called again at any time; the operators use the new grid from their next
call on. Under MPI every rank gives the vertices of its own pixels; the
vertices on the upper side of its pixels come from the neighbouring rank
through the ghost layer of the displacement field (the whole grid, the same
on every rank, is accepted as well).

```python
disc = domain.Discretization(cell, nb_of_pixels_global=(64, 64),
                             element_type='bilinear_rectangle', grid='adapted')
x, phase = grid_adaptation.zecevic(disc, geometry='circle_inclusion')   # any method
disc.grid.set_grid_deformation(x, phase=phase)
C.s[..., disc.grid.phase == 0] = C_inclusion                            # one material per pixel
disc.apply_system_matrix_mugrid(C, u, Ku, formulation='small_strain')   # the physical K
```

The three changes of §8.2 live in `muFFTTO/domain.py` and nowhere else:

| method | on an adapted grid |
|---|---|
| `apply_gradient_operator_mugrid` (and the symmetrized one) | $B u \to (B u)\,F^{-1}$ (`grid.apply_F_inv`) |
| `apply_gradient_transposed_operator_mugrid` | $\sigma \to J\,\sigma\,F^{-T}$ before $B^T W$ (`grid.apply_F_inv_transposed`, $\times J$ with the weights) |
| `apply_N_transposed_operator_mugrid`, quadrature weights, `apply_quadrature_weights_on_gradient_field_mugrid`, `integrate_over_cell` | $W \to W J$ |
| `get_nodal_points_coordinates`, `get_quad_points_coordinates` | $X \to x = X + d$ (the local pixels of every MPI rank) |

Everything built from them (system matrix, right-hand side, stresses,
energies, the explicit-stress operators of the Newton solvers, the Jacobi
diagonal) acts on the physical grid without changes of its own; the material
models never see the grid. `grid.pull_back_tangent(C)` returns
$\tilde{\mathbb C}$ (of a field or a `ScaledMaterial`) for tools that need the
tangent itself, `grid.pull_back_compliance(S)` its counterpart for
compliances (§8.5). Operators with a stencil or a quadrature of their own
(Hessian, Laplacian, hourglass control, sparse assembly, density filter, error
bounds) get their own pull-back (§8.6).

Conventions:

* **The vertices are moved**; the map is multilinear inside a pixel.
  Elements with more nodes per pixel (biquadratic) place their further nodes
  on this map (subparametric elements).
* **$E$ is physical**: $u = E\cdot x + \tilde u$, $\langle\nabla_x u\rangle = E$.
  (The former `*_deformed_grid` methods prescribed $u = E\cdot X + \tilde u$;
  since $x - X = d$ is periodic, the two differ by a periodic function only,
  and $\mathbb C^{\rm eff}$ is the same.) $\lvert\varphi(Y)\rvert = \lvert Y\rvert$,
  so averages divide by the cell volume as before.
* **One material per pixel**, as on the regular grid; `grid.phase` holds the
  phase of the local pixels if the adaptation method gave one.
* **Validity**: $J > 0$ at the quadrature points of every element (the
  corners of an element may fold, e.g. an element that degenerates towards a
  triangle).

### 8.4 Adaptation methods

An adaptation method is a function of the discretization that returns the
vertex coordinates `x` (and, if it decides them, the phase of every pixel);
the library only needs `x`. The methods of `muFFTTO/grid_adaptation.py`:

| method | what it does | dim |
|---|---|---|
| `zecevic(disc, geometry)` | interface-fitted grid (springs, Zecevic et al.) | 2D |
| `snap(disc, geometry)` | nodes snapped onto the interface along the grid edges | 2D |
| `graded(disc, focus, strength)` | nodes clustered towards a point, a line or a plane | 2D, 3D |
| `zecevic(disc, geometry, grading=...)` | graded and fitted | 2D |
| `image_geometry(image)` | a geometry from an image (Otsu's threshold), for the methods above | 2D |
| `pixel_phase(disc, geometry, x=None)` | the phase at the pixel centres of any grid (graded, regular) | 2D, 3D |

**Interface-fitted grids** (`zecevic`, `snap`). `geometry` is a name of
`muFFTTO.geometry` or a function `phase(points)` returning 0 / 1 on the unit
cell, stretched to the cell.

* `zecevic`: every pixel keeps the phase of its centre on the regular grid;
  the nodes of the staircase boundary between the phases move onto the
  interface (springs along the boundary chains distribute them evenly, then a
  projection), and the interior nodes follow by weighted springs
  $k = 1/(\mathrm{dist}+a)^b$, $\mathrm{dist}$ the grid distance to the
  boundary. The springs act on the node *displacement*,
  $\sum_k k_k\,(d_k - d) = 0$, so the regular grid is their equilibrium and
  only the moves of the boundary spread into the interior. (Springs on the
  positions, $\sum_k k_k\,(x_k - x) = 0$, pull the whole grid towards the
  stiff springs at the interface when $k$ varies; the grid is then so
  compressed there that most interface nodes cannot reach the interface
  without an invalid element.) A move that would make $J$ at a Gauss point
  smaller than `min_jacobian` is undone. No pixel changes its phase, so no
  element is cut by the interface (up to its curvature within an element):
  on a circle the misassigned area falls as $O(h^2)$, and the effective
  bulk modulus of Hashin's coated cylinder converges as $O(h^2)$ instead of
  $O(h)$ on the regular grid
  (`examples/grid_adaptation/example_2D_adapted_grid_hashin.py`).
* `snap`: detected corners get the nearest node, every grid edge crossed by
  the interface moves its closer end onto the crossing, Laplace relaxation of
  the rest; the phase of an element is the majority of its area. Cheaper, but
  elements crossed diagonally by the interface stay cut.

On a body with faces (§9) both take the geometry on the body (its unit cell,
stretched to the body), keep the void frame where it is, and let the nodes of
a face slide along it (`boundary='sliding'`, the default: the face stays
planar, as a sliding face needs) or keep them (`boundary='fixed'`); outside the
body the geometry takes the phase of the nearest body point, so the faces are
not interfaces. Internally these are fixed components of the node
displacement (`adapt_grid(..., fixed_components=...)`).

`cache=folder` stores the grid (NetCDF, every rank writes its part) and
reads it again on a later call with the same parameters, also on another
number of ranks. The file name is a hash of the parameters and of the
geometry sampled on the image the method uses, so a function `phase(points)`
is recognized by what it returns, not by its name.

**Under MPI** every rank computes the part of the grid of its own pixels,
nothing is computed on one rank for all. A rank holds

* its vertices and one layer of ghost vertices around them: after every step
  (a spring sweep, a move of the boundary vertices) the ghost layer is
  exchanged with the neighbouring ranks through a muGrid field, so a vertex
  sees its four neighbours whichever rank owns them;
* an image of the interface (signed distance and normal) of its part plus a
  halo of a few pixels. The image samples the same fine pixels of the cell on
  every rank, so the interface is the same everywhere.

What concerns the whole grid is decided together: every rank finds the
corners of the interface in its part and all ranks gather them in one order;
a corner goes to the nearest candidate vertex of all ranks (the first in the
whole grid on ties), `snap` releases the snapped vertex with the largest
move of all ranks, and the iterations stop when the largest move of all
ranks is small. Every step is thus the same as on one process, and the grid
is the same, bit for bit, on any number of ranks
(`test/test_grid_adaptation.py::test_serial_and_mpi_give_the_same_grids`).
`gather(disc, array)` collects the parts on rank 0, for plots and files.

**Graded grids** (`graded`, 2D and 3D). Every axis
with a focus is graded on its own, a separable map, so grid lines, faces and
planes of nodes stay planar. With $s$ the fraction of the axis (of the body on
an axis with faces), $c$ the focus and $\alpha$ the strength
(`graded_axis`):

* a periodic axis: $g(s) = s - \frac{\alpha}{2\pi}\sin\big(2\pi(s-c)\big)$,
  spacing $g' = 1 - \alpha\cos\big(2\pi(s-c)\big)$;
* an axis with faces: two half cosines that meet at the focus,
  $g(s) = s + \frac{\alpha c}{\pi}\sin\frac{\pi s}{c}$ for $s \le c$ and
  $g(s) = s - \frac{\alpha(1-c)}{\pi}\sin\frac{\pi(s-c)}{1-c}$ for $s \ge c$,
  so that $g(0)=0$, $g(1)=1$ (the faces stay) and $g'$, $g''$ are continuous
  at the focus.

In both, $g(c) = c$ and the spacing is $(1-\alpha)h$ at the focus and
$(1+\alpha)h$ farthest from it (half a period away, or at the faces);
$g' \ge 1-\alpha > 0$ keeps the grid valid. A focus on a face refines only
that face. The notched plate of the fracture examples is $c = 1/2$,
$\alpha = 3/4$ on y.

**Graded and fitted** (`zecevic(..., grading={'focus': ..., 'strength': ...})`,
also `snap`). With $\varphi_g$ the graded map, the interface is fitted on the
regular grid to the geometry pulled back by the grading,
$\mathrm{phase}(\varphi_g(X))$, and the fitted grid is then graded,
$x = \varphi_g(X + d_{\rm fit})$. A node on the pulled-back interface lands on
the interface, and $J = J_g\,J_{\rm fit} > 0$.

**A geometry from an image** (`image_geometry(image, threshold=None)`):
phase 1 where the image, interpolated bilinearly between its pixel centres, is
above the threshold, by default Otsu's (`otsu_threshold`: the split of the
gray values into two classes with the largest between-class variance
$w_0 w_1 (\mu_0-\mu_1)^2$). The interface is the contour line of the image,
resolved to its pixels; the image should be finer than the grid. Two phases
only. Layout `image[i, j]`, i along x (an image read with matplotlib is
`image[::-1].T`).

**A new method** needs no change of the library. It is a function that
returns

* `x`: the vertex coordinates `[dim, nx, ny(, nz)]` of the local pixels (of
  this MPI rank), the vertex of a pixel being its lower-left corner, with
  $x - X$ periodic;
* optionally `phase` `[nx, ny(, nz)]`, the phase of every local pixel on the
  new grid, if the method decides it.

By convention it takes the discretization first, `method(disc, geometry,
**options) -> x, phase`, so it knows the grid size, the cell and its pixels
(`disc.fft.icoords`, their global indices). An analytic map is one line,
`x = phi(disc.grid.regular_vertex_coordinates())`, and needs no
communication. A method in which a vertex depends on its neighbours (springs,
smoothing) exchanges the ghost layer after every step, as `zecevic` does
(`_Part` in `grid_adaptation.py`). `set_grid_deformation(x, phase)` checks
the shapes and $J > 0$.

Examples (`examples/grid_adaptation/`): `example_2D_adaptation_methods.py`
(all methods on a microstructure from an image),
`example_2D_adapted_grid_hashin.py` (convergence of the effective bulk modulus
on regular and fitted grids), `example_2D_adapted_grid_elasticity.py`
(circle inclusion, one discretization adapted with `zecevic` and `snap`,
compared with a fine regular grid),
`example_2D_homogenization_{conductivity,elasticity}_transformed_grid.py`
(an analytic sinusoidal map) and `example_2D_adapted_grid_preconditioners.py`
(the five preconditioners of §8.5 on a fitted grid, the same
$\mathbb C^{\rm eff}$).

### 8.5 Preconditioners on adapted grids

On the regular grid, where the unknowns live, the system matrix of the adapted
grid is $K = B^T W\,\tilde{\mathbb C}\,B$ (§8.2). Each preconditioner takes
from this form what it can use:

| preconditioner | on an adapted grid |
|---|---|
| Green (`preconditioners.Green`) | $K^{\rm ref} = B^T W\,\mathbb C^{\rm ref} B$ of the regular grid: it must be the same in every pixel for the FFT to diagonalise it, so it does not see the grid |
| Jacobi (`preconditioners.Jacobi`) | $D^{-1}$, $D$ the diagonal of the physical $K$ (Dirac combs through $K$) |
| Green–Jacobi (`preconditioners.GreenJacobi`) | $D^{-1/2}\,G\,D^{-1/2}$, $D$ as for Jacobi |
| Dual (`preconditioners.Dual`) | $G\,K^{\rm reg}(\mathbb C^{\rm ref}\tilde{\mathbb S}\,\mathbb C^{\rm ref})\,G$: the dual of $\tilde{\mathbb C}$ (below) |
| multigrid (`multigrid.Multigrid`) | fine level $B^T W\,\tilde{\mathbb C}\,B$ itself, coarse levels regular grids with $\tilde{\mathbb C}$ averaged (below) |

**Dual.** The dual material of the regular grid is
$\mathbb C^{\rm ref}\mathbb C^{-1}\mathbb C^{\rm ref}$. On the adapted grid
the material of the regular grid is $\tilde{\mathbb C}$; for small strain it
is singular on $\{W F : W \text{ skew}\}$ instead of the skew tensors. Its
dual uses the pulled-back compliance

$$
\tilde{\mathbb S}_{iJkL} = \frac1J\,F_{jJ}\,\mathbb S_{ijkl}\,F_{lL},
\qquad \mathbb S = \mathbb C^{-1}\ \text{(on the symmetric strains)},
$$

the compliance of the flux of the regular grid $\tau = J\sigma F^{-T}$:
$\int\sigma:\mathbb S:\sigma\,dx = \int\tau:\tilde{\mathbb S}:\tau\,dX$
(conductivity: $\tilde A^{-1} = F^T A^{-1} F/J$). For an invertible tangent
$\tilde{\mathbb S} = \tilde{\mathbb C}^{-1}$; for small strain it is a
generalised inverse, $\tilde{\mathbb C}\tilde{\mathbb S}\tilde{\mathbb C} = \tilde{\mathbb C}$.
The dual material $\mathbb C^{\rm ref}\tilde{\mathbb S}\,\mathbb C^{\rm ref}$
is a tangent of the regular grid, applied there (`with disc.regular_grid()`);
for $F = I$ it is the dual material of the regular grid. The physical dual
material applied with the physical $K$ would miss the grid: in 1D ($F = J$)
$K = K^{\rm reg}(\mathbb C/J)$, whose dual is
$K^{\rm reg}((\mathbb C^{\rm ref})^2 J/\mathbb C)$, while the physical one
gives $K^{\rm reg}((\mathbb C^{\rm ref})^2/(\mathbb C J))$, off by $J^2$.
A `ScaledMaterial` $s\,\mathbb C^{\rm ref}$ still needs no update: the dual
material is $D_1/s$, with $D_1$ that of $\mathbb C^{\rm ref}$ on the grid,
divided by the current scale at every application
(`grid.pull_back_compliance`, `preconditioners.dual_material`).

**Multigrid.** On an adapted grid the levels hold a full tangent field instead
of the scale (`tensor_material`, the default there); the usage stays the same
(write `mg.scale`, call `mg.setup()`):

* `setup()` writes $\tilde{\mathbb C} = J F^{-1}(s\,\mathbb C_0)F^{-T}$ into the
  fine level (`grid.pull_back_tangent`). Its stencil operator on the regular
  grid is the physical $K$ (`mg.apply_K`).
* The coarse levels are regular grids. In reference coordinates their nodal
  spaces are nested in the fine one, so the prolongation $P$ is that of the
  regular hierarchy. Each holds $\tilde{\mathbb C}$ averaged by the rules of
  the regular hierarchy: triangles the mean of the four fine triangles (the
  exact Galerkin operator), rectangles and hexahedra the mean of the fine
  cell in each quadrant or octant.
* $\lambda_{\max}$ of the Chebyshev smoother comes from the power iteration;
  the guaranteed bound needs the material $s\,\mathbb C_0$ on every level.
* Under MPI the agglomerated coarse levels on rank 0 receive the tangent field.
* One-point hexahedra with hourglass control: the fine level adds the
  hourglass control of the physical grid with $s\,\mathbb C_0$ (§8.6), the
  one-point coarse levels that of the regular grid with their averaged
  tangent.
* Not available: the fused operator and single precision.

**After `set_grid_deformation`** recompute what depends on the grid: `update`
of Jacobi, Green–Jacobi and Dual, `setup()` of the multigrid. The Green
operator stays.

### 8.6 Further operators on adapted grids

The operators below have a stencil or a quadrature of their own, so the three
changes of §8.3 do not reach them; each gets its own pull-back. On a new
adapted grid ($F = I$) each one equals the operator of the regular grid (the
density filter only for linear triangles, below). The tests check each
against finite differences or its transpose, and on 2 MPI ranks and the GPU
where the operator runs there (`test/test_grids.py`,
`test_density_filter.py`, `test_error_bounds.py`, `test_sparse_assembly.py`).

| operator | on an adapted grid |
|---|---|
| Hessian (`apply_hessian_operator_to_{scalar,vector}_field_mugrid` and transposes) | $H_x u = F^{-T}\,[H_X u - \nabla_x u\cdot H_X x]\,F^{-1}$ (below) |
| Laplacian (`apply_laplacian_operator_mugrid` and transpose) | $\Delta_x u = \operatorname{tr} H_x u$; on the regular grid the Laplacian stencil of the element |
| hourglass control (`trilinear_hexahedron_1Q_hg`) | hourglass strain $\tilde q = H u - \nabla_x u\cdot H x$, mode stiffness of $\tilde{\mathbb C}$ (below) |
| `sparse_assembly.SparseAssembly` | $B_a$ of the regular grid, the tangent of the physical gradient pulled back: $K = B^T W\,[J\,\mathrm{tangent}(B F^{-1})\,F^{-T}]$ |
| nodal (lumped) integrals | node $n$ weighted with its volume change $J_n = (N^T W J\,1)_n / (N^T W\,1)_n$ (`grid.nodal_volume_change()`) |
| topology optimization | the nodal double well with $J_n$; the sensitivities through the operators above, the hourglass part with the weights $w_q J$ |
| `density_filter.HelmholtzFilter` | the filter of the physical grid (below) |
| `error_bounds.TwoSidedBounds2D` | physical gradients and weights; the projection by PCG (below) |
| `visualization_utils.get_grid_coords_two_dim` | the moved nodes, with the periodic copies |

**Hessian.** Differentiating $\nabla_X u = \nabla_x u\,F$ once more gives
$H_X u = F^T (H_x u)\,F + \nabla_x u\cdot H_X x$, where $H_X x = H_X d$ are
the second derivatives of the map (`grid.map_hessian()`, from the Hessian
stencil of the element). Hence

$$
H_x u = F^{-T}\,\big[H_X u - \nabla_x u\cdot H_X x\big]\,F^{-1} ,
$$

and its transpose with the physical weights is

$$
H_x^T W_x\,\tau = H_X^T W\,\tilde\tau - B^T W\,[\sigma\,F^{-T}] ,
\qquad \tilde\tau = J\,F^{-1}\tau F^{-T} ,\quad
\sigma_{iC} = \tilde\tau_{iAD}\,(H_X x)_{CAD} .
$$

The Laplacian is the trace of $H_x u$, its transpose $H_x^T W_x[\tau I]$.
The raw stencil `disc.laplacian` acts on the regular grid.

**Hourglass control.** The one-point hexahedron integrates at the voxel
centre and adds the stiffness $\varepsilon\,H^T\kappa H$ of the four
hourglass modes (`muFFTTO/hourglass_control.py`). On an adapted grid a voxel
is a general hexahedron, and a physical linear field $u = G x$ has
$H u = G\,H x \ne 0$ in every voxel that is not a parallelepiped. The
correction of Flanagan & Belytschko removes it:

$$
\tilde q = H u - \nabla_x u\cdot H x ,
$$

with $\nabla_x u$ at the voxel centre, so that $\tilde q(G x) = 0$: the
control does not act on a constant physical strain, and right-hand sides and
homogenized stresses need no hourglass terms. The mode stiffness is that of
the pulled-back tangent, $\tilde\kappa_{i\alpha} = \sum_{D,E}
M_\alpha[D,E]\,\tilde{\mathbb C}_{iDiE}$. Both are exact for parallelepiped
voxels ($H x = 0$).

*Limitation.* The centre-point rule integrates the pulled-back problem exactly
only on parallelepiped voxels. On a curved grid the one-point element does not
pass the patch test; the error of $\mathbb C^{\rm eff}$ for a homogeneous
material vanishes under refinement. The uniform gradient of Flanagan &
Belytschko (the voxel mean of $\nabla_x N$) would remove the error; it is not
implemented. Use `trilinear_hexahedron` where this matters.

**Density filter.** On the regular grid the Helmholtz filter
$(I + r^2 L)\tilde\rho = \rho$ is solved exactly by FFT
(`muFFTTO/density_filter.py`). On an adapted grid it acts in physical space,
in finite-element form:

$$
(M + r^2 K)\,\tilde\rho = M\rho ,\qquad K = B_x^T W_x B_x ,\quad
M = \mathrm{diag}\big(\lvert\text{pixel}\rvert\,J_n\big) .
$$

It is solved by CG, preconditioned with the FFT filter of the regular grid
divided by the pixel volume. Constants and the physical mean
$\sum_n M_{nn}\rho_n$ are preserved. For linear triangles on the unmoved
grid it is the FFT filter ($K$ is the five-point stencil times the pixel
volume); other elements have a Laplacian of their own. The filter
$(M + r^2 K)^{-1} M$ is not symmetric; `apply_transpose` applies $M (M + r^2 K)^{-1}$ for the chain rule.
`length_scale_constraints` stays in pixel units, and
`measure_of_non_discreteness` takes optional `weights`.

**Two-sided bounds.** Linear triangles are mapped affinely, so on an adapted
grid the integrals of both bounds stay exact and the bounds stay guaranteed,
with physical gradients and weights. The projection onto divergence-free
fluxes is a Laplace problem of the physical grid. The Green operator no
longer solves it in one application; it preconditions a PCG instead, warm
started from the previous projection (`projection_tol`). The total-error
stopping rule also uses the PT estimate of the algebraic error, which is not
guaranteed (`docs/known_issues.md`).

**Stays on the regular grid.** The raw stencils `disc.gradient_op`,
`disc.laplacian` and `disc.hessian_op` (the `apply_*` methods are
grid-aware), and the Green operator (§8.5). The analytical double-well
functions of the topology optimization integrate on the triangles of the
regular grid and raise `NotImplementedError` on adapted grids; the nodal
versions work.

---

## 9. Bodies with faces: non-periodic boundary conditions

### 9.1 The body in a periodic cell

The FFT needs a periodic cell. A body whose faces are not periodic is placed
in one: the discretization surrounds it with a **void frame** (zero
stiffness) on every face that is not periodic. The void separates the body
from its periodic images, so these faces are free unless they are clamped.

```python
body = domain.Domain([1.0, 0.125], 'elasticity',
                     boundaries={'left': 'clamped', 'bottom': 'free'},   # right, top: free
                     void_thickness=0.0625)
disc = domain.Discretization(body, nb_of_pixels_global=(64, 8),        # the pixels of the body
                             element_type='bilinear_rectangle')
s.s[..., disc.body_pixel_mask()] = 1.0                                   # material on the body only
bc = disc.boundary_constraints()                                         # the clamp (u = 0)
f = disc.boundary_forces({'right': [0.0, -1e-4]})                        # a traction
M = preconditioners.CorrectedGreen(disc, C_ref, bc, formulation='small_strain')
```

| face kind | meaning |
|---|---|
| `'periodic'` | the body continues periodically (both faces of an axis, no frame) |
| `'free'` | no constraint; a traction from `boundary_forces`, else traction free |
| `'clamped'` | the value is prescribed on the face: all displacement components (or the temperature), zero unless set |
| `'sliding'` | elasticity: the normal displacement is prescribed, the face slides in its plane (a symmetry plane) |

A face that is not given is periodic, unless the opposite face is given: then
it is free. Mixed periodicity, e.g. a layer periodic in $x$ on a clamped
substrate, adds the frame in $y$ only.

The frame has $\lceil t/h\rceil$ pixels (at least one) on both sides of every
axis with faces of its own. Its thickness $t$ is physical: the smallest
eigenvalue of the preconditioned system depends on the geometry and on $t$,
not on $h$, if $t$ is fixed. `nb_of_pixels_global` counts the pixels of the
body; `disc.nb_of_pixels_global` is then the whole grid, `disc.domain` the
body, `disc.cell` the periodic cell, and the body starts at the pixel
`disc.body_pixel_offset` (at the position `disc.body_origin`).

### 9.2 Clamps and forces

The prescribed dofs ($m$ of them, projection $P$ onto them, $Q = I - P$) are
removed from the system; their values $u_D$ are lifted to the right-hand side
(`constraints.NodalConstraints`):

$$
Q K Q\,u = Q f - Q K P u_D , \qquad u \leftarrow Q u + P u_D .
$$

`disc.boundary_constraints(prescribed={face: value})` fixes the nodes of every
clamped (or sliding) face, on the **whole grid plane** of the face, through
the void frame. The void has zero stiffness, so this does not change the
problem, but the fixed dofs become full grid planes, which the corrected Green
inverts by FFT (§9.3).

`disc.boundary_forces({face: t})` gives the consistent nodal forces of a
traction $t$ (force per area), $f_a = \int N_a\, t\, dA$ over the face:
for a constant traction on the regular grid every pixel face on the face of
the body passes $t$ times its area in equal parts to its corners, so the
forces sum to $t$ times the area of the face (§9.4: tractions that vary,
faces of adapted grids).

### 9.3 The corrected Green preconditioner

With a reference material $\mathbb C_{\rm ref}$, $K_{\rm ref} = K(\mathbb C_{\rm ref})$
and the Green operator $G = K_{\rm ref}^{+}$ (applied by FFT, the zero
frequency omitted: $G N = 0$ for the translations $N$). The **projected
Green** $Q G Q$ is not the inverse of the constrained reference problem,
$Q G Q \neq (Q K_{\rm ref} Q)^{-1}$; its largest eigenvalue grows like $1/h$
for a clamped face, and so does the number of CG iterations.

The **corrected Green** (`preconditioners.CorrectedGreen`) is that inverse,

$$
M = (Q K_{\rm ref} Q)^{-1} \quad\text{on the free dofs} .
$$

Applying it to a residual $r$ means solving
$K_{\rm ref} z + P\lambda = r$, $P z = 0$ ($\lambda$: the reactions of the
reference problem at the fixed dofs). The first equation is solvable if
$N^T(r - \lambda) = 0$, and then $z = G(r - \lambda) - N\mu$; $P z = 0$ gives
the small bordered system

$$
\begin{bmatrix} S & P N \\ N^T P & 0 \end{bmatrix}
\begin{bmatrix} \lambda \\ \mu \end{bmatrix}
=
\begin{bmatrix} P G r \\ N^T r \end{bmatrix},
\qquad S = P G P ,
$$

with the **capacitance matrix** $S$ of the fixed dofs ($m \times m$,
symmetric positive definite). This is the capacitance-matrix method of fast
Poisson solvers on irregular domains (Buzbee et al. 1971; Proskurowski &
Widlund 1976), used as a preconditioner. One application costs two Green
applications and one solve with $S$; the translations are eliminated once
($W = S^{-1} P N$). Properties:

* **exact for the reference**: $M\,Q K_{\rm ref} Q = I$ on the free dofs;
* **eigenvalues at most 1**: if $\mathbb C \le \mathbb C_{\rm ref}$ at every
  quadrature point (void included), $Q K Q \le Q K_{\rm ref} Q$, so
  $\lambda_{\max}(M\,Q K Q) \le 1$, for any fixed set and any $h$;
* the system and its solution do not change, only the preconditioner.

**Solving with $S$.** $G$ is translation invariant, so if the fixed dofs are
full grid planes normal to one axis (one clamped face, or parallel faces),
$S$ is block-circulant along the planes: the FFT over the planes turns it
into one small block per in-plane wave number (as many rows as planes times
components), the response to a unit force at one node of every plane. The
solve is exact, needs one Green application per plane and component for the
setup, and is essentially free afterwards (`solver='planes'`). Planes of
several directions (the faces of a box) cross at the edges and break the
invariance; then an inner PCG solves with $S$, each family of parallel planes
inverted by its FFT (block Jacobi, the crossing dofs in every family that
contains them). Planes plus further fixed dofs $e$ (e.g. the nodes in contact
with an obstacle, on top of a clamped face): block elimination, the plane block
$p$ by its FFT solve and the further dofs by the Schur complement

$$
\big(S_{ee} - S_{ep} S_{pp}^{-1} S_{pe}\big)\,\lambda_e = g_e - S_{ep} S_{pp}^{-1} g_p ,
\qquad \lambda_p = S_{pp}^{-1}\,(g_p - S_{pe}\lambda_e),
$$

assembled once (one Green application and one plane solve per further dof)
and factorized. Arbitrary fixed dofs: $S$ assembled (one Green application per
fixed dof) and factorized (`'dense'`, for few dofs), or an inner CG with $S$
applied by one Green application per step (`'cg'`). An inner iteration must
be accurate (default relative residual $10^{-8}$, or $10^{-6}$ with the FFT
blocks): a loose inner solve makes the preconditioner change between outer
iterations, and the outer CG breaks down.

The fixed dofs are gathered on every MPI rank (a vector of length $m$), so the
small algebra is the same on every rank while the Green applications stay
distributed; on the GPU the Green applications run on the device.

Examples (`examples/boundary_conditions/`): a 2D cantilever (clamped line,
FFT along it, against Timoshenko's beam theory), a 3D box clamped on all faces
(inner PCG), a layer periodic in $x$ on a clamped substrate. Each prints the
iterations of the projected and the corrected Green under refinement.

### 9.4 Faces of adapted grids

The faces are given by node indices (`face_node_mask`, `body_pixel_mask`), so
the clamps hold on every grid. Where the nodes of a face are is up to the grid
(§8): they may move within the face (a grid graded along it) or out of it (a
bent or tilted surface; the body then has the shape of the moved grid).

**Forces** are integrals over the physical face. The nodes of a face cut it
into cells, segments in 2D and bilinear quadrilaterals in 3D (the faces of the
elements with one node per pixel), and every node $a$ gets

$$
f_a = \int_\Gamma N_a\, t\, dA ,
$$

with $N_a$ linear (bilinear) on each cell and 1 at node $a$, integrated with 2
Gauss points per direction: exact for a traction that is linear along a
straight face. The traction is a constant or a function of the physical
position, e.g. a pressure $p(x)$ on the top face:

```python
f = disc.boundary_forces({'top': lambda x: [0 * x[0], -p(x[0])]})
```

`constraints.face_nodes(disc, face)` gives the physical positions of the nodes
of a face on every MPI rank (for plots, contact zones, pressures).

**Sliding faces** fix the displacement along their axis, which is the normal
only if the face is a plane normal to the axis. On an adapted grid
`boundary_constraints` checks that the nodes of every sliding face stay in one
such plane. Clamped and free faces may be curved. The void frame has to stay a
valid grid ($J > 0$), but its shape does not matter: where a face moves out of
its plane, move the frame with it.

**The corrected Green** inverts the clamped reference problem of the regular
grid (§9.3). Like `Green` (§8.5) it does not see the grid: the clamp is still
inverted exactly, and the number of iterations grows with the distortion of
the grid as for a periodic cell.

**Contact by Dirichlet conditions.** A frictionless contact with a rigid
obstacle prescribes the normal displacement at the nodes in contact. These are
prescribed dofs on top of the clamps:

```python
bc = disc.boundary_constraints(extra_mask=contact, extra_values=obstacle)    # clamps + contact dofs
...                                                                          # CG with CorrectedGreen
reaction = bc.reactions(K, u)                                                # P (K u - f): contact forces
```

The corrected Green keeps the FFT solve of the clamped planes and handles the
contact dofs by the Schur complement above. An active set finds the contact
zone: release the nodes with a tensile reaction, add the nodes that penetrate
the obstacle, until nothing changes
(`examples/boundary_conditions/example_2D_hertz_contact_graded_grid.py`: a
rigid cylinder on a layer, against Hertz).

**Direct solvers.** The nodes inside the void frame (`disc.void_node_mask()`)
have no stiffness: CG does not mind, a factorization does.
`boundary_constraints(fix_void_nodes=True)` fixes them too, and
`bc.fixed_unknowns` gives the fixed dofs as indices into `field.s.ravel()`, the
`fixed` unknowns of `solvers_nonlinear.trust_region_exact` (start point:
`bc.impose_prescribed_values`); `examples/boundary_conditions/
example_2D_buckling_elastica.py` (a clamped column buckles at Euler's load and
follows the elastica).

**Elements with several nodes per pixel** (biquadratic): with the vertices
moved, their further nodes lie on the bilinear map of the pixel (§8.3), so a
curved face is a polygon with a kink at every vertex. Given the positions of
all nodes (`grid.regular_node_coordinates()` layout), the elements are
isoparametric and their edges follow the curve; in a third-medium Hertz
contact this is the difference between a peak pressure 5 % and 1 % above Hertz
at 64 pixels. Forces on their faces are not implemented.

## 10. Notation and array conventions

### 10.1 Index letters in variable names

Variable names carry their array layout as a suffix. For example,
`u_inxyz` has `.s` shape `[i, n, x, y, z]`.

| letter | meaning | size |
|---|---|---|
| `i, j, k, l` | tensor components (also `f`, `d`, `a`, `b`, `c` in some places) | $d$, or 1 for a scalar unknown |
| `f` | components of the unknown | `unknown_shape[0]` (1 or $d$) |
| `d`, `e` | derivative direction (in stencils) | $d$ |
| `n` | nodal sub-point within a pixel | `nb_nodes_per_pixel` |
| `q` | quadrature sub-point within a pixel (real-space fields) | `nb_quad_points_per_pixel` |
| `x, y, z` | pixel indices (local MPI subdomain) | `nb_of_pixels` |
| `q, k, s` **after** the components in Fourier fields (e.g. `_fnfnqks`) | wave-vector indices, **not** quadrature points | Fourier grid |
| `i, j, k` **after** `n` in stencils (`_dqnijk`) | pixel offsets 0/1 per direction | 2 each |
| `1` | a size-1 axis (scalar) | 1 |

### 10.2 Field shapes (`.s` view)

| field | shape | factory |
|---|---|---|
| unknown, rhs, adjoint | `[f, n, x, y(, z)]` | `get_unknown_size_field` |
| phase field / nodal scalar | `[1, n, x, y(, z)]` | `get_scalar_field` |
| gradient / strain / stress / flux | `[f, d, q, x, y(, z)]` | `get_gradient_size_field` |
| Hessian / Laplacian of the unknown | `[f, d, d, q, x, y(, z)]` / `[f, 1, q, x, y(, z)]` | `get_hessian_size_field` / `get_laplacian_size_field` |
| scalar at quadrature points ($\lambda$, $\mu$, $\det F$, $\rho(x_q)$) | `[1, 1, q, x, y(, z)]` | `get_quad_field_scalar` |
| conductivity tensor | `[d, d, q, x, y(, z)]` | `get_material_data_size_field_mugrid` |
| stiffness / tangent | `[d, d, d, d, q, x, y(, z)]` | `get_material_data_size_field_mugrid` |
| Green preconditioner | `[f, n, f, n, ξ...]` (complex) | `preconditioners.green_symbol` |
| Jacobi scaling $D^{-1/2}$ | `[f, n, x, y(, z)]` | `preconditioners.jacobi_inverse_sqrt` |
| gradient stencil `B_grad_at_pixel_dqnijk` | `[d, q, n, 2, 2(, 2)]` | element data |

### 10.3 Glossary

| term | meaning |
|---|---|
| cell problem | periodic boundary value problem on $Y$ for the fluctuation $\tilde u$ under a macro gradient $E$ |
| fluctuation $\tilde u$ | periodic part of the field; the solver's unknown |
| macro gradient $E$ | prescribed average gradient (temperature gradient, small strain, or displacement gradient $H$) |
| effective / homogenized tensor | $\mathbb C^{\rm eff}$ with $\langle\sigma\rangle = \mathbb C^{\rm eff}:E$ |
| $B$, $B^TW$ | discrete gradient (nodes → quadrature points) and weighted divergence (quadrature points → nodes) |
| $N$, $N^TW$ | interpolation (nodes → quadrature points) and its weighted transpose |
| $K = B^TW\mathbb CB$ | system matrix (stiffness/conductance), applied matrix-free |
| reference material $\mathbb C^{\rm ref}$ | homogeneous material defining the Green preconditioner |
| Green preconditioner | $\mathcal F^{-1}[\hat K^{\rm ref}(\xi)]^{-1}\mathcal F$ |
| Jacobi | diagonal scaling $\mathrm{diag}(K)^{-1}$ (stored as $D^{-1/2}$) |
| ghost layer | halo of one pixel, filled by `communicate_ghosts` |
| `.s` / `.sg` | muGrid views without / with ghost layers |
| SIMP | $\mathbb C(\rho) = (\mathbb C_1-\mathbb C_0)\rho^p+\mathbb C_0$ |
| double well | $\rho^2(1-\rho)^2$, penalizes intermediate densities |
| $\eta$ | phase-field interface width |
| adjoint field $\lambda$ | solution of $K\lambda=-\partial f/\partial\tilde u$ |
| $F$, $\det F$ (grid adaptation) | gradient of the reference → deformed grid map |
| $F$, $P$ (finite strain) | deformation gradient and first Piola–Kirchhoff stress |

---

## References

* H. Moulinec, P. Suquet. *A numerical method for computing the overall
  response of nonlinear composites with complex microstructure.* Computer
  Methods in Applied Mechanics and Engineering 157 (1998) 69–94.
* J. Zeman, T. W. J. de Geus, J. Vondřejc, R. H. J. Peerlings,
  M. G. D. Geers. *A finite element perspective on nonlinear FFT-based
  micromechanical simulations.* International Journal for Numerical Methods
  in Engineering 111 (2017) 903–926.
* R. J. Leute, M. Ladecký, A. Falsafi, I. Jödicke, I. Pultarová, J. Zeman,
  T. Junge, L. Pastewka. *Elimination of ringing artifacts by finite-element
  projection in FFT-based homogenization.* Journal of Computational Physics
  453 (2022) 110931.
* M. Ladecký, R. J. Leute, A. Falsafi, I. Pultarová, L. Pastewka, T. Junge,
  J. Zeman. *An optimal preconditioned FFT-accelerated finite element solver
  for homogenization.* Applied Mathematics and Computation 446 (2023) 127835.
* M. R. Hestenes, E. Stiefel. *Methods of conjugate gradients for solving
  linear systems.* Journal of Research of the National Bureau of Standards 49
  (1952) 409–436.
* Y. Saad. *Iterative Methods for Sparse Linear Systems*, 2nd ed. SIAM, 2003.
* G. Meurant, J. Papež, P. Tichý. *Accurate error estimation in CG.*
  Numerical Algorithms 88 (2021). (Basis of `findS` and
  `conjugate_gradients`.)
* G. Meurant, P. Tichý. Block CG / DR-PBCG. This is the Algorithm 5 cited in
  `solvers.dr_pbcg_mugrid`; see that docstring for the reference used.
* M. P. Bendsøe, O. Sigmund. *Topology Optimization: Theory, Methods and
  Applications.* Springer, 2003.
* R. H. Byrd, P. Lu, J. Nocedal, C. Zhu. *A limited memory algorithm for bound
  constrained optimization.* SIAM Journal on Scientific Computing 16 (1995)
  1190–1208.
* D. P. Kingma, J. Ba. *Adam: A method for stochastic optimization.* ICLR
  2015. (`solvers.adam`)
* M. Zecevic, R. A. Lebensohn, L. Capolungo. *Achieving geometric accuracy in
  FFT-based micromechanical models using conformal grid.* Mechanics of
  Materials 212 (2026) 105512, doi:10.1016/j.mechmat.2025.105512.
* N. Otsu. *A threshold selection method from gray-level histograms.* IEEE
  Transactions on Systems, Man, and Cybernetics 9 (1979) 62–66.
  (`grid_adaptation.otsu_threshold`)
