This file lists all changes to the code

Unreleased
----------

* Split of `domain.py`, the module layout of the restructuring (before the rename to muMechanics):
  - `domain.py` keeps the physical problem, `PeriodicUnitCell` and `Domain`; the `Discretization` (grid, fields,
    operators, system matrix) is in the new `discretization.py`. `domain.Discretization` stays importable.
  - `discretization_library.py` is now `elements.py`.
  - The Green and Jacobi building blocks moved from the discretization to `preconditioners.py`, the dense system
    matrix to `sparse_assembly.py`.
  - One field getter per shape (22 became 9), one Hessian operator for scalars and vectors, one integral over the
    cell (`integrate_over_cell`, which no longer changes its argument).
  - Removed without replacement (no caller): the numpy constitutive maps `apply_material_data`,
    `evaluate_material_model` and `apply_material_data_{elasticity,conductivity}`, `scale_field_mugrid`, `roll`,
    `get_discretization_info`, `get_domain_boundary_pixel_mask` (superseded by `Domain`), the module functions
    `compute_stress_difference`, `integrate_flux_field`, `get_gauss_points_and_weights`, and in `elements.py` the
    helpers of the flat node layout (issue #11).
  - Results are unchanged: the moved Green symbol, Jacobi diagonal and element stencils are bit for bit those of
    before, and every example prints the same numbers.

  Old names and their replacements (methods of `Discretization` unless a module is named):

  | old | new |
  |---|---|
  | `get_temperature_sized_field`, `get_displacement_sized_field` | `get_unknown_size_field` |
  | `get_temperature_gradient_size_field`, `get_displacement_gradient_sized_field`, `get_strain_sized_field`, `get_stress_sized_field` | `get_gradient_size_field` |
  | `get_{temperature,displacement}_hessian_size_field(_mugrid_compatible)` | `get_hessian_size_field` |
  | `get_displacement_laplacian_at_quad_field` | `get_laplacian_size_field` |
  | `get_gradient_of_scalar_field(name)` | `get_custom_size_quad_field(name, (1, d))` |
  | `get_material_data_size_field`, `get_temperature_material_data_size_field` | `get_material_data_size_field_mugrid` |
  | `apply_hessian_operator(_transposed)_to_{scalar,vector}_field_mugrid` | `apply_hessian_operator(_transposed)_mugrid` |
  | `get_rhs`, `get_macro_gradient_field`, `get_homogenized_stress`, `get_rhs_explicit_stress` | the `_mugrid` methods |
  | `evaluate_field_at_quad_points` | `apply_N_operator_mugrid` |
  | `integrate_over_cell_mugrid` (multiplied its argument by the weights) | `integrate_over_cell` |
  | `apply_quadrature_weights(_conductivity, _elasticity)`, `apply_quadrature_weights_on_gradient_field` | `apply_quadrature_weights_on_gradient_field_mugrid`, `integrate_over_cell` |
  | `get_preconditioner_Green_mugrid(C_ref, ...)` | `preconditioners.green_symbol(disc, C_ref, ...)` |
  | `apply_preconditioner_mugrid(G, r, z)` | `preconditioners.apply_green_symbol(disc, G, r, z)` |
  | `get_preconditioner_Jacobi_mugrid(material, ...)` | `preconditioners.jacobi_inverse_sqrt(disc, material=..., ...)`; `constitutive=` is gone, pass the explicit-stress system matrix as `operator=` |
  | `get_system_matrix_mugrid(material, formulation)` | `sparse_assembly.dense_system_matrix(disc, material, formulation)` |
  | `domain.ScaledMaterial`, `domain.quad_point_blocks` | `material_data.ScaledMaterial`, `tensor_operations.quad_point_blocks` |
  | `domain.integrate_field`, `domain.GlobalReduction` | `discretization.integrate_field`, `discretization.GlobalReduction` |
  | `discretization_library.get_shape_function_gradient_matrix(domain, element_type)` | `elements.attach_element(discretization, element_type)` |

* Adapted grids, step A1 of the restructuring: `Discretization(..., grid='regular' | 'adapted')`.
  The adaptation is separate from the discretization: `grid='adapted'` starts as the regular grid, and
  `disc.grid.set_grid_deformation(x, phase=None)` moves its vertices to `x` (from any algorithm), as often as needed.
  - New `muFFTTO/grids.py`: `RegularGrid` (default) and `AdaptedGrid` (`set_grid_deformation`, which checks
    `J > 0` and leaves the grid unchanged otherwise; `regular_vertex_coordinates()`; `F_inv`, `J`, `min_J`,
    `max_J`; `phase` of the local pixels).
  - `grid_adaptation.zecevic(disc, geometry, ...)` and `grid_adaptation.snap(...)` return the vertex coordinates and
    the pixel phase of an interface-fitted grid for a discretization (distributed over the MPI ranks in step A4).
  - The gradient operator, its transpose, the interpolation transpose and the quadrature weights include the grid
    map (`grad_x = grad_X . F^-1`, `W_x = W J`), so the system matrix, right-hand side, stresses, energies and the
    explicit-stress operators act on the physical grid, for small and finite strain (Newton-CG converges
    quadratically on adapted grids). The macroscopic gradient is physical (`u = E . x + u~`).
    Results on regular grids are bit-identical.
  - The Green preconditioner keeps the operator of the regular grid (`Discretization.regular_grid()`); the Jacobi
    and Green-Jacobi diagonal is that of the physical `K`.
  - Removed `get_rhs_mugrid_deformed_grid`, `get_homogenized_stress_mugrid_deformed_grid` and
    `apply_system_matrix_mugrid_deformed_grid` (step A2): the plain methods act on the grid of the discretization.
    The two `examples/grid_adaptation/*_transformed_grid.py` examples use `set_grid_deformation` and give the
    former results; `docs/theory.md` section 8 describes the new design.
  - Hessian operators, hourglass control, sparse assembly and the two-sided error bounds raised
    `NotImplementedError` on adapted grids; they followed in step A5 (below).
  - The topology-optimization functions use the operators of the discretization instead of its stencils.
  - Fixed `geometry.circle_inclusion` for point lists `[2, N]` (as `grid_adaptation` passes them).
  - Example `examples/grid_adaptation/example_2D_adapted_grid_elasticity.py` (one discretization adapted with two
    methods), tests `test/test_grids.py`.

* Adapted grids, step A3: all five preconditioners work on adapted grids (`docs/theory.md` section 8.5).
  - `Dual`: the dual of the pulled-back tangent, `C_ref S~ C_ref` with the pulled-back compliance
    `S~ = F^T C^-1 F / J` (new `AdaptedGrid.pull_back_compliance`), applied with the stiffness of the regular grid.
    A `ScaledMaterial` still needs no update. Unchanged (bit-identical) on regular grids.
  - `multigrid.Multigrid` on adapted grids: every level holds a full tangent (`tensor_material`, the default on
    adapted grids), the fine level the pulled-back tangent of `s C_0` (its operator is the physical `K`), the
    coarse levels its average; `lmax` by power iteration (new default `lmax=None`: `'bound'` on regular grids,
    `'power'` with a tensor material); MPI agglomeration passes the tangent on. Not with the fused operator or
    single precision (hourglass control: step A5).
  - `multigrid.Multigrid` with `bilinear_rectangle`: the coarse Gauss point in quadrant (i, j) takes the mean of the
    fine pixel (2I+i, 2J+j), as the octant rule in 3D. Before, the triangle rule was applied and two of the four
    coarse Gauss points had no material. Elements with several nodes per pixel raise `NotImplementedError`.
  - `AdaptedGrid.pull_back_tangent` accepts a `ScaledMaterial`.
  - After `set_grid_deformation`: `update` Jacobi, Green-Jacobi and Dual, `setup()` the multigrid.
  - Example `examples/grid_adaptation/example_2D_adapted_grid_preconditioners.py` (the five preconditioners on a
    fitted grid, the same effective stiffness); tests in `test/test_grids.py` (on a fitted grid, F = I equals the
    regular grid, 2 MPI ranks with the agglomerated coarse levels, GPU) and the Q1 case of `test/test_multigrid.py`.

* Adapted grids, step A5: every operator of the library acts on the physical grid (`docs/theory.md` section 8.6).
  On a new adapted grid (F = I) each equals the operator of the regular grid (the density filter: for linear
  triangles); results on regular grids are bit-identical.
  - Hessian operators (scalar, vector, transposed): the physical Hessian `H_x u = F^-T [H_X u - grad_x u . H_X x]
    F^-1` (new `AdaptedGrid.map_hessian`, `apply_hessian_pull`, `hessian_fluxes`).
  - New `Discretization.apply_laplacian_operator_mugrid` and `apply_laplacian_operator_transposed_mugrid`: the
    Laplacian stencil of the element on the regular grid, the trace of the physical Hessian on an adapted grid.
    The raw stencils `disc.laplacian`, `disc.gradient_op`, `disc.hessian_op` act on the regular grid.
  - Hourglass control of `trilinear_hexahedron_1Q_hg` on adapted grids (Flanagan-Belytschko correction
    `q~ = H u - grad_x u . H x`, mode stiffness of the pulled-back tangent; new `AdaptedGrid.map_hourglass_strain`),
    with all five preconditioners, also the multigrid. On curved grids the one-point element does not pass the
    patch test (`docs/known_issues.md`).
  - `SparseAssembly` on adapted grids: the tangent of the physical gradient, pulled back (the matrix-free `K`).
  - `apply_quadrature_weights_conductivity` with the physical weights; `integrate_field` and
    `integrate_flux_field` accept weights per quadrature point.
  - New `AdaptedGrid.nodal_volume_change()` (`J_n`): the nodal double well of the topology optimization weights
    every node with it; the hourglass part of the adjoint sensitivity uses the physical weights. The analytical
    double-well functions raise `NotImplementedError` on adapted grids. Sensitivities checked by finite
    differences on mapped grids (elasticity and conductivity).
  - `density_filter.HelmholtzFilter` on adapted grids: the filter of the physical grid, `(M + r^2 K) rho~ = M rho`,
    by CG preconditioned with the FFT filter (new arguments `tol`, attribute `iterations`); `apply_transpose` is
    its transpose `M (M + r^2 K)^-1`. `measure_of_non_discreteness(..., weights=None)`.
  - `error_bounds.TwoSidedBounds2D` on adapted grids (still guaranteed: the triangles are mapped affinely); the
    projection by PCG with the Green operator of the regular grid (new argument `projection_tol`).
  - Fixed `Discretization.get_quad_points_coordinates` under MPI (it built the global grid; now the local pixels).
  - `visualization_utils.get_grid_coords_two_dim` (new); `get_deformed_grid_coords_two_dim` uses the grid of the
    discretization by default and now also moves the periodic copy nodes with the grid displacement.
  - Removed the warning of `apply_N_operator_mugrid` for several nodes per pixel.
  - Tests in `test/test_grids.py` (Hessian, Laplacian, hourglass control, TO; 2 MPI ranks, GPU),
    `test_density_filter.py`, `test_error_bounds.py`, `test_sparse_assembly.py`.

* Adapted grids, step A4: more adaptation methods in `muFFTTO/grid_adaptation.py` (`docs/theory.md` section 8.4).
  - `graded(disc, focus, strength)`: a grid graded towards a point, a line or a plane (2D and 3D; a separable map,
    spacing `(1 - strength) h` at the focus, faces and void frame of a body kept), the axis map `graded_axis`.
  - `zecevic(..., grading={'focus': ..., 'strength': ...})` and `snap(...)`: graded and fitted (the fit in the
    graded coordinates, then graded; the nodes stay on the interface).
  - `image_geometry(image, threshold=None)` and `otsu_threshold(image)`: a geometry from a gray image (Otsu's
    threshold, numpy only), for `zecevic`, `snap` and `pixel_phase`.
  - `pixel_phase(disc, geometry, x=None)`: the phase at the pixel centres of any grid (graded, regular; default the
    grid of the discretization).
  - Distributed adaptation: every MPI rank computes the vertices of its own pixels. `zecevic`, `snap`, `graded` and
    `pixel_phase` return the local part (`[2, nx, ny]`); `set_grid_deformation`, `regular_vertex_coordinates()` and
    `regular_node_coordinates()` work on the local pixels (`set_grid_deformation` still accepts the whole grid). A
    rank holds its vertices, one layer of ghost vertices (exchanged by muGrid after every step) and an image of the
    interface around its part; which vertex takes a corner, which snapped vertex is released and when the iterations
    stop are decided by all ranks together, so the grid is the same, bit for bit, on any number of ranks. Corners are
    detected at the vertices of the contour line (they no longer depend on where a contour line starts). The cache is
    NetCDF (every rank writes its part, any number of ranks reads it). New `gather(disc, array)`: the whole array on
    rank 0, for plots. Removed `project_nodes_to_interface` (unused).
  - `zecevic(..., cache=folder)`, `snap(...)`: the grid is stored and read again by a call with the same parameters
    (keyed by a hash of the parameters and of the sampled geometry).
  - `plot_grid(..., periodic_copies=True)`: the periodic images too, for grids whose vertices left the cell.
  - Fixed `zecevic`: the interior springs acted on the node positions with varying stiffness, which pulled the whole
    grid towards the interface (the regular grid was not their equilibrium); most interface nodes then could not
    reach the interface without an invalid element (on a circle 20 of 104 at 64 x 64, min J = 0.01 h^2). They act on
    the displacement now: every interface node on the interface, no cut element on a circle from 64 x 64, min J about
    0.15 h^2, the misassigned area 10 to 100 times smaller. Grids of `zecevic` differ from before; `snap` is
    unchanged (uniform springs).
  - The notched-plate fracture example uses `grid_adaptation.graded` (the same grid).
  - Removed the earlier adaptation modules, which `grid_adaptation.py` replaces: `grid_adaptation_methods_Zecevic`
    (circle; `zecevic` with `'circle_inclusion'` fits better: misassigned area 2e-6 instead of 3e-5 and min J
    0.16 h^2 instead of 0.02 h^2 on 64 x 64), `grid_adaptation_methods_Zecevic_arbitrary` and `otsu` (images:
    `image_geometry`, `otsu_threshold`, without OpenCV), `analytical_grid_adaptation` (non-periodic reference:
    `zecevic(..., boundary='fixed')` on a body with faces) and its test.
  - Examples `examples/grid_adaptation/example_2D_adaptation_methods.py` (all methods on a microstructure from an
    image) and `example_2D_adapted_grid_hashin.py` (Hashin's coated cylinder: the effective bulk modulus converges
    as O(h^2) on the fitted grid, O(h) on the regular grid); tests `test/test_grid_adaptation.py`.

* Non-periodic boundary conditions, steps B1-B3 of the restructuring (`docs/theory.md` section 9).
  - New `domain.Domain(domain_size, problem_type, boundaries={face: kind}, void_thickness=t)`: a body whose faces
    are `'periodic'`, `'free'`, `'clamped'` or `'sliding'` (a face that is not given is periodic, or free opposite a
    given one). `Discretization(body, nb_of_pixels_global=<pixels of the body>)` computes on the body surrounded by a
    void frame of `ceil(t / h)` pixels on every face that is not periodic (`disc.domain`, `disc.nb_body_pixels`,
    `disc.body_pixel_offset`, `disc.body_origin`). `PeriodicUnitCell` is a domain with all faces periodic
    (unchanged).
  - `disc.body_pixel_mask()`, `disc.face_node_mask(face, through_void=False)`, `disc.boundary_constraints(prescribed)`
    (a `NodalConstraints` that fixes the whole grid plane of every clamped or sliding face, through the void frame),
    `disc.boundary_forces({face: traction})` (consistent nodal forces); also as functions in `constraints.py`.
  - New `preconditioners.CorrectedGreen(disc, C_ref, constraints)`: the inverse of the clamped reference problem
    `(Q K_ref Q)^-1` by the capacitance matrix of the fixed dofs, solved by an FFT over full clamped planes, an
    inner PCG with the plane FFTs (planes of several directions), dense or by inner CG. Eigenvalues at most 1 for
    `C <= C_ref`; the number of CG iterations does not grow under refinement (the projected Green's does). MPI and
    GPU. Ported from the corrected-Green study (`muFFTTO-dual-preconditioner`, `linear_elastic_mesh_study`).
  - Examples `examples/boundary_conditions/` (2D cantilever, 3D clamped box, layer on a substrate), tests
    `test/test_boundaries.py` (the Domain API reproduces the hand-built cantilever, beam theory, exact inverse of the
    reference, spectrum bounded by 1, mesh independence, 2 MPI ranks, GPU).
  - Not yet: faces of adapted grids (`boundary_forces` raises), forces for elements with several nodes per pixel.
    Faces of adapted grids followed in step B4 (below).

* Examples on bodies with faces (2026-12-04):
  - `phase_field_fracture.CrackDensity.apply_operator(..., solid_q=1.0)` and `.rhs(..., solid_q=1.0)`: the damage
    equation in the material only (1 in the material, 0 in a void frame or a notch), with the natural boundary
    condition on its faces. Default unchanged, bit for bit.
  - Example `examples/phase_field_fracture/example_2D_phase_field_fracture_notched_plate.py`: the single-edge-notched
    tension test (a plate pulled by its grips, `Domain` + `CorrectedGreen`) on a regular grid and on a grid graded
    towards the crack path, against Griffith with the toughness the grid dissipates.
  - `examples/internal_contact/`: `example_2D_third_medium_contact_mean_strain.py` (periodic cell, mean shear)
    replaces `Example_2d_third_medium_contact_tr_minimal.py`, which failed silently from $H_{10} = -0.44$ on
    (`docs/known_issues.md` "Fixed"); `example_2D_third_medium_contact_dirichlet.py` loads the same frame by two
    grips (Dirichlet conditions, corrected Green). The two scripts have the same structure.
  - `docs/examples/boundary_conditions.md` (the page of `examples/boundary_conditions/`); the pages of internal
    contact and phase-field fracture describe the new examples.
  - Every example builds the Green preconditioner with `preconditioners.Green(disc, C_ref)` and passes
    `prec=preconditioner.apply`, instead of `get_preconditioner_Green_mugrid` and a wrapper around
    `apply_preconditioner_mugrid` (the same operator; results equal up to round-off, `docs/examples` and
    `docs/theory.md` section 5.6 updated). The Green-Jacobi and dual preconditioners of the comparison examples
    stay written out.
  - `examples/homogenization/constrained_nodes/`: the clamped beam (2D) and the twisted beam (3D) are bodies with
    faces (`Domain`, `boundary_constraints`, `boundary_forces`, `CorrectedGreen`) instead of hand-built masks and
    nodal forces; same deflection and twist. The plate with a pressurized hole is a free body (its constraint mask
    was empty) and checks the average-stress theorem. The periodic example with constrained nodes keeps
    `NodalConstraints` by hand.

* Grid adaptation, materials and the finite-strain TO example (2026-12-03, `docs/known_issues.md` "Fixed"):
  - `grid_adaptation`: rectangular grids of square pixels (`adapt_grid(..., cell=, fixed_components=)`); on a body
    with faces `zecevic` / `snap` take the geometry on the body, keep the void frame and let the face nodes slide
    along the faces (`boundary='sliding'`) or keep them (`'fixed'`). Square grids bit-identical.
  - `get_lame_parameters_from_bulk_and_shear` uses the 3D bulk modulus in 2D too (plane strain), like
    `get_elastic_material_tensor` (it used the in-plane one; results of 2D callers change).
  - `get_orthotropic_stiffness_tensor_plane_stress` (the former formula); `..._plane_strain` needs `E3`, `nu13`,
    `nu23` and returns the in-plane block of the 3D stiffness.
  - `examples/topology_optimization_finite_strain/example_2D_finite_strain_TO.py`: the state by NuMPI's trust-region
    Newton-CG (it stopped at the first indefinite tangent); it runs again.

* Contact and direct solvers with boundary conditions; isoparametric biquadratic elements (2026-12-03):
  - `disc.boundary_constraints(prescribed, extra_mask=..., extra_values=..., fix_void_nodes=False)`: further
    prescribed dofs (e.g. the nodes in contact with an obstacle) on top of the faces, and the nodes inside the void
    frame fixed for a direct solver (`disc.void_node_mask()`); `NodalConstraints.reactions(K, u, f)` (`P (K u - f)`,
    contact or support forces) and `NodalConstraints.fixed_unknowns` (flat indices for
    `solvers_nonlinear.trust_region_exact`).
  - `CorrectedGreen` with full planes and further fixed dofs: the planes keep their FFT solve, the further dofs a
    Schur complement (`'planes'`, `nb_extra`); the Hertz contact example uses it instead of the dense solve.
  - `grid.set_grid_deformation` also takes the positions of all nodes (`grid.regular_node_coordinates()`): biquadratic
    elements are then isoparametric (curved rows of nodes with quadratic edges).
  - Example `examples/boundary_conditions/example_2D_buckling_elastica.py`: a column clamped at both ends,
    compressed by a prescribed displacement (finite strain, Q2, trust region with a sparse direct solver), buckles at
    Euler's load and follows the elastica; figure and video.
  - Removed the unused `v0_otsu`, `v0_grid_adaptation_arbitrary`, `v1_grid_adaptation_methods_Zecevic` and
    `v1_grid_adaptation_methods_Zecevic_arbitrary`.

* Library inspection (2026-12-03, `docs/known_issues.md` "Fixed"):
  - A discretization builds its element once (it was built twice): about half the setup time.
  - JAX (shape-function derivatives of the reference element only) runs on the CPU unless `JAX_PLATFORMS` is set:
    it no longer takes the GPU memory that the CuPy fields need.
  - The Green preconditioner finds the zero frequency from the Fourier frequencies (`fft.ifftfreq`) instead of
    assuming that it sits where the real-space origin is; results unchanged, 4 MPI ranks tested.
  - Removed the stale "not tested for multiple nodal points per pixel" warnings; the operator setup catches only a
    missing stencil and names the right operator.

* Faces of adapted grids, step B4 of the restructuring (`docs/theory.md` section 9.4).
  - `boundary_forces` integrates over the physical face, where the nodes of the grid are: `f_a = int N_a t dA` over
    the segments (2D) or bilinear quadrilaterals (3D) between the face nodes, 2 Gauss points per direction. A
    traction is a constant or a function `t(x)` of the physical position. On the regular grid the forces of a constant
    traction are those of B1 (to round-off).
  - New `constraints.face_nodes(disc, face)`: the physical positions of the nodes of a face, gathered on every MPI
    rank (the periodic axes of the face closed), and the local nodes on it.
  - `boundary_constraints` checks on an adapted grid that every sliding face is still a plane normal to its axis
    (its constraint fixes the axis component); clamped and free faces may be curved.
  - `CorrectedGreen` works on adapted grids unchanged: it inverts the clamped reference problem of the regular grid
    (as `Green`, it does not see the grid).
  - Example `examples/boundary_conditions/example_2D_hertz_contact_graded_grid.py`: a rigid cylinder pressed into a
    layer, the contact by Dirichlet conditions (active set) on a regular and a graded grid, against Hertz. Tests: forces
    over bent and tilted faces (2D, 3D), patch test on distorted grids with sliding faces (Q1, P1, hexahedra), the
    sliding-face check, the adapted cases in the serial = 2 ranks and CPU = GPU tests.
  - `examples/boundary_conditions/overview_boundary_conditions.py`: one overview sheet of the boundary conditions
    (B1-B4), every panel computed with the library.
  - Still not: forces for elements with several nodes per pixel (biquadratic).

* Direct solution of (finite-strain) cell problems, serial:
  - `muFFTTO/direct_solvers.py`: symmetric sparse factorisation with the inertia (number of negative eigenvalues);
    backends SciPy (default, SuperLU without pivoting, pip-installable), MUMPS and cuDSS (optional).
  - `muFFTTO/sparse_assembly.py`: the system matrix `B^T W tangent B` assembled element by element from any
    pixel-local tangent (equals the matrix-free operator), `bordered` for an extra macroscopic unknown.
  - `solvers_nonlinear.trust_region_exact`: trust-region Newton with the exact subproblem (More-Sorensen, hard
    case), reports the negative eigenvalues of the Hessian at the solution (buckling).
* `ScaledMaterial` moved to `muFFTTO/material_data.py`; `quad_point_blocks` to `tensor_operations` (both still
  available from `domain` until its split, above).
* Fixed `Discretization.subdomain_locations_no_buffers` (+1 per axis under MPI).

* Consolidation (2026-11-18, `maintenance/CONSOLIDATION_PLAN.md`): muFFTTO is the readable prototyping library;
  the studies moved to separate repositories (`muFFTTO-dual-preconditioner`, `muFFTTO-multigrid`, `muFFTTO-contact`,
  `muFFTTO-stefanus`, each with a frozen copy of the library at tag `pre-consolidation`).
  - Requires muGrid >= 1.6.1. Global reductions through the muGrid communicator (`Discretization.mpi_reduction` is a
    `GlobalReduction`: whole arrays or along axes, numpy or cupy, on the discretization's own communicator).
  - One CG: `solvers.conjugate_gradients`, stopped on the energy-error estimate (adaptive delay, minimum 10,
    relative tolerance 1e-6, warm start relative to `||x_0||_K`), returns `(x, info)`. Removed
    `conjugate_gradients_mugrid` (residual CG: `muGrid.Solvers.conjugate_gradients`),
    `conjugate_gradients_mugrid_experimental`, `___PCG`, `Richardson`, `adam`, the `cg_stop` / `r_tol` options and
    `topology_optimization.energy_stop_kwargs`.
  - New `muFFTTO/preconditioners.py`: `Green` (muGrid's preconditioner for one node per pixel), `Jacobi`,
    `GreenJacobi` (muGrid), `Dual` (`G K(C_ref C^-1 C_ref) G`), `dual_material`.
  - New `muFFTTO/phase_field_fracture.py`: AT1/AT2 material models (degradation, crack density and damage
    operator, none/Amor/spectral splits, history field); example
    `examples/phase_field_fracture/example_2D_phase_field_fracture_AT1_AT2.py`.
  - `geometry.correlated_random_field` (2D/3D smooth periodic random field).
  - Merged the multigrid preconditioner (`muFFTTO/multigrid.py`) and the fused GPU kernels of the large-3D-TO work.
  - Examples curated to one per feature (26 + AT1/AT2); run outputs are no longer tracked.
* `muFFTTO/density_filter.py`: Helmholtz density filter (exact FFT solve) and Heaviside projection with chain rule
  and beta continuation, an alternative to the phase-field regularization (tests: `test/test_density_filter.py`,
  docs: theory section 7.5). `RobustFilterAndProjection`: eroded / intermediate / dilated designs (robust
  formulation, minimum feature size).
* Fix: `sensitivity_stress_and_adjoint_FE_NEW` (elasticity) and its conductivity counterpart measured the relative
  adjoint CG tolerance (`r_tol=True`, default) against the residual of the warm start instead of the right-hand
  side. When the warm start was already (nearly) the adjoint solution -- the objective evaluated twice at one
  design, or at the tiny steps of a backtracking line search -- that residual was round-off, CG iterated in noise
  and returned a wrong adjoint (sensitivities off by more than 100 %, or "Hessian is not positive definite").
  L-BFGS then stalled. Now `|r| <= cg_tol |b|`. Test: `test/test_adjoint_warm_start.py` (fails on the old code).

v0.0.1
------

* Initial release