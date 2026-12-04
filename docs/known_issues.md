# Known issues

These issues were noticed while documenting the library in October 2026,
mostly by reading the code. The first section lists what has been fixed since;
each fix has a test in `test/test_regressions.py`. Line numbers are left out
because they change; search for the function name instead. Issues that belong
to a single example are listed at the end of that example's walkthrough page in
[`examples/`](examples/).

## Fixed

| Where | What was wrong |
|-------|----------------|
| `examples/internal_contact/Example_2d_third_medium_contact_tr_minimal.py` | From the shear $H_{10} = -0.44$ on (32 x 32 pixels) the start of an increment inverted an element of the squeezed third medium; the energy returned $10^{30}$ with a zero gradient, so the trust region reported convergence at once, and all later increments printed `nan` stresses. Replaced by `example_2D_third_medium_contact_mean_strain.py` (and its Dirichlet companion): an increment whose start inverts an element, or that does not converge, is halved, and the loading ends at $H_{10} = -0.4$, where every increment converges (2026-12-04). |
| `domain.py` `Discretization.get_flux_field_mugrid` | The einsum `'ij...,uj...->uj...'` computed $(\sum_i A_{ij})\,g_j$ instead of $A_{ij} g_j$, which is wrong for non-diagonal conductivity. It now uses `->ui...`, matching `apply_material_data_conductivity_mugrid`. |
| `domain.py` (16 places), `microstructure_library.get_geometry` | `raise ("...")` raised a string, so Python gave a generic `TypeError` and the message was lost. These now raise `TypeError("...")` / `NotImplementedError("...")` with the message. |
| `domain.py` `integrate_field`, `integrate_flux_field` | Both einsums were invalid in NumPy, so the functions always failed. They now sum over all quadrature and pixel axes. |
| `domain.py` | Removed 7 legacy methods that failed as soon as they were called: `get_system_matrix`, `get_preconditioner_Jacoby`, `apply_system_matrix`, `apply_system_matrix_explicit_stress`, `get_preconditioner_Green_fast`, `get_preconditioner_NEW`, `get_preconditioner_Jacoby_fast`. The working `_mugrid` versions remain. `apply_preconditioner_NEW` is kept because `apply_preconditioner_Green_Jacobi_full` uses it. That pair is unused, and its Jacobi input came from the removed `get_preconditioner_Jacoby_fast`. |
| `solvers_nonlinear.solve_finite_strain_newton_cg` | The identity was never added, so $F = H + \nabla\tilde u$. The solver now starts from $F = I$, $\tilde u = 0$. A new `newton_atol` argument accepts a state that is already in equilibrium, such as a homogeneous cell, without solving a linear system for round-off noise. |
| `solvers.py` `conjugate_gradients_mugrid`, `conjugate_gradients_mugrid_experimental`, `dr_pbcg_mugrid` | With `rtol=True`, the initial-guess check still used the absolute `tol`. A small right-hand side therefore returned the initial guess unsolved. With `rtol=True`, the initial guess is now accepted only if its residual is exactly zero. |
| `solvers.py` experimental CG, `___PCG`, `findS` | `Reduction.sum`/`.max` was applied to values that were already global, which multiplied the energy-error estimate by the number of ranks. Plain sums are now used. `___PCG` also no longer crashes on `list + float`, and checks `den > 0`. |
| `solvers.adam` | It crashed when `callback=None`, and it stopped as "converged" after any uphill step. It also tested against the new $\varphi$ instead of the previous one, and printed on every rank. All four are fixed. |
| `material_models.get_orthotropic_stiffness_tensor_plane_strain` | `nu21 = nu12*E1/E2` contradicted the symmetry $\nu_{21}/E_2 = \nu_{12}/E_1$. It is now `nu12*E2/E1`. |
| `material_models.compute_Voigt_notation_4order` | Now raises `ValueError` for dim ∉ {2, 3} instead of `UnboundLocalError`. |
| `microstructure_library` (superseded, see the next row) | `'abs_val'` now works in 3D. `'symmetric_linear'` no longer modifies the caller's `coordinates`. `'uniform_x1'`, which had no implementation, is no longer accepted. `check_equal_number_of_voxels` now rejects non-cubic grids. `visualize_voxels(figure=...)` no longer raises `NameError`. |
| `topology_optimization.py` | Deleted 11 legacy functions that could no longer run, about 1,500 lines: `objective_function_small_strain_pixel`, `objective_function_small_strain_FE_testing`, `compute_double_well_potential_Gauss_quad`, `partial_der_of_double_well_potential_wrt_density_NEW`, `partial_derivative_of_energy_equivalence_wrt_phase_field_FE`, `partial_derivative_of_objective_function_stress_equivalence_wrt_phase_field_pixel`, `sensitivity_with_adjoint_problem_pixel`, `sensitivity_with_adjoint_problem_FE_NEW`, `sensitivity_elastic_energy_and_adjoint_FE_NEW`, `sensitivity_with_adjoint_problem_FE_weights`, `sensitivity_with_adjoint_problem_FE_testing`. They called removed methods, expected an old tuple-returning `evaluate_field_at_quad_points`, or left out required arguments. None of them was used by the examples or tests. |
| `microstructure_library.py` | The 2,600-line geometry catalogue was replaced by the new `muFFTTO/geometry.py`. That module has composable periodic shapes, evaluates point-wise on local coordinates (so it is MPI-parallel), and keeps a registry of named geometries. Only the 5 geometries used by the examples remain: `square_inclusion`, `circle_inclusion`, `random_distribution`, `contact_test_geometry_1` and `contact_test_geometry_2`. They are bit-identical to before (`test/test_geometry.py`). The exception is `random_distribution`, which is now hash-based, so it gives the same field for any number of MPI ranks. `get_geometry` is kept as a thin wrapper, and `visualize_voxels` moved to `visualization_utils`. |
| all contractions | The code mixed the reversed contraction $C_{ijkl}\varepsilon_{lk}$ with silent symmetry assumptions. It now uses the standard $C_{ijkl}\varepsilon_{kl}$ (and $A_{ij}g_j$) everywhere, and stores the Neo-Hookean tangent as $\partial P_{ij}/\partial F_{kl}$. Explicit transposes are used where the maths needs them: $\mathbb C^T$ / $A^T$ in the adjoint right-hand sides, and the full gradient of $\lambda$ in the sensitivity. `Discretization.assert_material_symmetry` checks the symmetries the methods require (major for CG/adjoint, minor for small strain) where material data enters a solve. See theory §2.3. |
| `topology_optimization_conductivity.adjoint_potential` | Ghosts were refreshed on the empty output field instead of the flux that $B^T$ reads, so the `adjoint_energy` diagnostic was wrong. The sensitivities were not affected. |
| `domain.get_preconditioner_Green_mugrid` | Removed debug prints. |
| `domain.py` `Discretization.__init__` | `mpi_reduction` used `MPI.COMM_WORLD` whatever communicator was passed in. It is now a `GlobalReduction` on the discretization's muGrid communicator (2026-11-18). |
| `solvers.py` | The residual CG, the multi-criterion experimental CG and their `rtol` inconsistencies are gone (2026-11-18): one `conjugate_gradients` with the energy-error stop. |
| tests | `test/conftest.py` selects the non-interactive matplotlib backend, so tests that call `plt.show()` no longer block `pytest` or the pre-commit hook. |
| `visualization_utils.get_deformed_grid_coords_two_dim` | The periodic copy nodes (last row/column) did not get the grid displacement. They now do (2026-12-03, `get_grid_coords_two_dim`; test in `test/test_grids.py`). |
| `domain.py` `Discretization.get_quad_points_coordinates` | It built the coordinates of the global grid, so the shapes did not match the local field under MPI. It now takes the local pixels of every rank (2026-12-03, test in `test/test_grids.py`). |
| `domain.py` `get_preconditioner_Green_mugrid` | The zero-frequency block was located with the real-space `fft.icoords`: it assumed that the rank that owns the pixel at the origin also holds $k=0$, at the first place of its Fourier subdomain. It now finds $k=0$ from `fft.ifftfreq` (`Discretization._zero_frequency_index`). With muGrid's decompositions (2 and 4 ranks, 2D and 3D) both coincide, so no result changes (2026-12-03; 4 ranks in `test/test_boundaries.py`). |
| `domain.py` `Discretization.__init__` | The element was built twice, the second time after its attributes had been reset, which doubled the setup time of a discretization (e.g. 1.3 s instead of 0.7 s for Q2) and the zero-Laplacian warning. It is built once (2026-12-03). |
| `discretization_library.py` | JAX, which only differentiates the shape functions of the reference element, started on the GPU of the machine if there was one, and took most of its memory at the first element setup: the CuPy fields could run out of memory, or JAX failed when the memory was in use. JAX now runs on the CPU unless `JAX_PLATFORMS` is set (2026-12-03). |
| `domain.py` | The warnings "... is not tested for multiple nodal points per pixel" (gradient, Hessian, `apply_N_transposed_operator_mugrid`) were stale: these operators are tested with biquadratic elements (`test_grids`, `test_gradients`, `test_boundaries`, `test_sparse_assembly`). Removed. The operator setup caught every exception (bare `except`) and reported a missing Laplacian as `interpolation_op`; it catches the missing stencil only and names it (2026-12-03). |
| `grids.AdaptedGrid.set_grid_deformation` (biquadratic elements) | It took the vertices only; the further nodes lay on the bilinear map of the pixel (subparametric), so a curved surface was a polygon with a kink at every vertex: in the third-medium Hertz contact (Q2, Dirichlet loading) the peak pressure was 11 % (n = 32) and 5 % (n = 64) above Hertz. It also takes the positions of all nodes (`regular_node_coordinates()` layout): isoparametric, 2 % and 1 %, the same as the study's own map (2026-12-03, `test/test_grids.py`). |
| `material_models.get_lame_parameters_from_bulk_and_shear(dim=2)` | It used λ = K - G (K the in-plane bulk modulus), `get_elastic_material_tensor` λ = K - 2/3 μ (K the 3D bulk modulus, plane strain), and `example_2D_homogenization_elasticity.py` combined the 3D K of `get_bulk_and_shear_modulus` with the first: a wrong material. Both use the 3D bulk modulus now (2026-12-03, `test/test_regressions.py`). |
| `material_models.get_orthotropic_stiffness_tensor_plane_strain` (name) | It returned the reduced plane-*stress* stiffness. That is now `get_orthotropic_stiffness_tensor_plane_stress`; the plane-strain function takes the out-of-plane constants (`E3`, `nu13`, `nu23`) and returns the in-plane block of the 3D stiffness, and raises without them (2026-12-03). |
| `examples/topology_optimization_finite_strain/example_2D_finite_strain_TO.py` | The Newton tangent became indefinite in the first design evaluation (thin members buckle) and CG stopped with `(p, K p) <= 0`. The state is now the minimum of the strain energy by NuMPI's trust-region Newton-CG, which follows negative curvature: 210 L-BFGS iterations, 68 s, mismatch 0.14 (2026-12-03). |
| `grid_adaptation` | Square grids on the unit cell only, and on a body with faces the methods saw the whole cell and moved the face and frame nodes. Rectangular grids of square pixels; on a body the geometry is given on the body, the frame stays and the face nodes slide along the face or stay (`boundary=`). Square grids: bit-identical (2026-12-03, `test/test_grids.py`). |

## Open: may affect results

| Where | Issue |
|-------|-------|
| one-point hexahedra (`trilinear_hexahedron_1Q*`) on a curved adapted grid | The centre-point rule integrates the pulled-back problem exactly only on parallelepiped voxels, so the element does not pass the patch test there: a homogeneous material gives a small nonzero right-hand side, and its $\mathbb C^{\rm eff}$ has a relative error that vanishes under refinement (about 8e-7 on 4³ voxels to 5e-9 on 32³ for a smooth map). The uniform gradient of Flanagan & Belytschko would remove it; it is not implemented. `trilinear_hexahedron` passes the patch test (theory §8.6). |
| `error_bounds.TotalErrorStoppingRule` on adapted grids | The two-sided bounds stay guaranteed, but the rule compares them with the PT estimate of the algebraic error, which is not guaranteed. With the Green preconditioner of the regular grid, PCG has plateaus on which the estimate is much smaller than the true algebraic error, so the rule can stop before the algebraic error is below `theta` times the width of the interval. |

## Open: legacy code that cannot run

Not removed yet.

- `grid_adaptation_methods_Zecevic.py`: the default `ref_grid_coords_ixyz=None` is not handled. Several helpers assume square grids (`N = shape[0]`).

## Open: questionable geometry and semantics

- `domain.py`: the default `communicator=` argument is evaluated at import time.
- The raw stencils `disc.gradient_op`, `disc.laplacian` and `disc.hessian_op` act on the regular grid, also when
  the grid is adapted; the `apply_*` methods of `Discretization` are grid-aware. The NetCDF variant of the
  third-medium contact example (`Example_2d_third_medium_contact_tr_minimal_net_cdf.py`) calls
  `discretization.laplacian` directly; on an adapted grid it would need `apply_laplacian_operator_mugrid`.
- `domain.py`: the 3D node offsets in `__init__` look inconsistent (node 7 gets the z half-pixel twice).
- `discretization_library.trilinear_hex_1Q`: Q1 elements with one-point integration have hourglass modes. This may be intentional.
