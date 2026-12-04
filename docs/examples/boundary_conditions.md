# Bodies with faces: clamps, forces and contact

Examples: [`examples/boundary_conditions/`](../../examples/boundary_conditions/)

| File | What it shows |
|---|---|
| `example_2D_cantilever.py` | a beam clamped at one face and loaded by a traction on the other, against Timoshenko; projected against corrected Green under refinement |
| `example_2D_layer_on_substrate.py` | mixed periodicity: a layer periodic in x with stiff inclusions on a clamped substrate |
| `example_3D_clamped_box.py` | a cube with a spherical hole, clamped on all six faces, under its own weight |
| `example_2D_hertz_contact_graded_grid.py` | a rigid cylinder pressed into a layer: contact by Dirichlet conditions and an active set, on a regular and a graded grid, against Hertz |
| `example_2D_buckling_elastica.py` | a column clamped at both ends, compressed by a prescribed displacement at finite strain, against Euler's elastica (figure and video) |
| `overview_boundary_conditions.py` | one sheet with all of the above, every panel computed with the library |

The same interface is used by
[`phase_field_fracture/example_2D_phase_field_fracture_notched_plate.py`](phase_field_fracture.md) (a notched plate
pulled by its grips) and
[`internal_contact/example_2D_third_medium_contact_dirichlet.py`](internal_contact.md) (third-medium contact in a
body held by two grips).

Background: [the body in a periodic cell](../theory.md#91-the-body-in-a-periodic-cell),
[clamps and forces](../theory.md#92-clamps-and-forces),
[the corrected Green preconditioner](../theory.md#93-the-corrected-green-preconditioner),
[faces of adapted grids](../theory.md#94-faces-of-adapted-grids).

## What is solved

muFFTTO computes on a periodic cell. A body with faces is placed in that cell with a void frame (zero stiffness) of a
fixed physical thickness around every face that is not periodic. The frame separates the body from its periodic
images, so such a face is free unless it is clamped. Every face has one of four kinds:

| kind | meaning |
|---|---|
| `'periodic'` | the body continues periodically (both faces of an axis) |
| `'free'` | traction free, or a traction from `boundary_forces` |
| `'clamped'` | all displacement components prescribed (zero unless set) |
| `'sliding'` | the normal displacement prescribed, the face slides in its plane (a symmetry plane) |

The prescribed dofs are split off by the projection $P$ onto them and $Q=I-P$ onto the free dofs. With the prescribed
values $u_D$ and the nodal forces $f$, CG solves

$$Q K Q\,u = Q f - Q K P u_D,\qquad u \leftarrow u + P u_D .$$

The reactions at the prescribed dofs are $P(Ku-f)$.

## The interface

```python
body = domain.Domain([L, H], 'elasticity', boundaries={'left': 'clamped', 'right': 'free',
                                                       'bottom': 'free', 'top': 'free'}, void_thickness=t)
disc = domain.Discretization(body, nb_of_pixels_global=(n_L, n_H), element_type='bilinear_rectangle')
bc = disc.boundary_constraints(prescribed={'left': [0.0, 0.0]})    # a NodalConstraints of the clamped faces
f = disc.boundary_forces({'right': [0.0, -1e-3]})                  # consistent nodal forces of a traction
M = preconditioners.CorrectedGreen(disc, C_ref, bc, formulation='small_strain')

bc.apply_to_rhs(f, K)                                               # Q f - Q K P u_D
solvers.conjugate_gradients(comm, disc.field_collection, bc.project_operator(K), f, u, M.apply)
bc.impose_prescribed_values(u)
reaction = bc.reactions(K, u)                                       # P (K u - f)
```

- `nb_of_pixels_global` counts the pixels of the body; the frame adds `ceil(void_thickness / h)` pixels on each
  face that is not periodic. `disc.body_pixel_mask()` gives the pixels of the body.
- A traction can be constant or a function `t(x)` of the position on the face.
- `bc.set_prescribed_values(values)` changes the prescribed values in a load step; the prescribed dofs stay the same.
- `boundary_constraints(extra_mask=..., extra_values=...)` adds further prescribed dofs, e.g. the nodes in contact
  with a rigid obstacle.
- `fix_void_nodes=True` also fixes the nodes that touch no pixel of the body. A direct solver needs this, CG does
  not.
- `bc.fixed_unknowns` gives the flat indices of the fixed dofs, for `solvers_nonlinear.trust_region_exact`.

## Preconditioners

- **Projected Green** $QGQ$ is the Green operator of the reference material with the prescribed dofs projected out.
  It does not know the clamp: its largest eigenvalue grows like $1/h$, and so does the number of CG iterations.
- **Corrected Green** $(QK_{\rm ref}Q)^{-1}$ is the inverse of the clamped reference problem: two Green applications
  and a small solve with the capacitance matrix of the prescribed dofs.
  - A clamped face fixes a full grid plane, which an FFT over the plane inverts exactly.
  - Planes of several directions (a box) are solved by an inner PCG.
  - Further prescribed dofs (contact nodes) are handled by a Schur complement.
  - For $C\le C_{\rm ref}$ the eigenvalues are at most 1, and the number of iterations does not grow under
    refinement.

## The examples

**`example_2D_cantilever.py`** clamps the left face of a beam ($1\times0.125$, plane strain) and puts a uniform
shear traction on the right face. It refines the grid and prints the iterations of both preconditioners and the tip
deflection against Timoshenko's beam theory.

**`example_2D_layer_on_substrate.py`** has faces in y only: left and right are not given, so they are periodic, and
the frame is added in y. The clamped dofs are one full grid line, inverted by an FFT along it. The inclusions are
stiffer than the reference, so the eigenvalues are no longer bounded by 1, but the clamp costs nothing extra.

**`example_3D_clamped_box.py`** clamps all six faces of a cube with a spherical hole. The clamped dofs are six
planes, two per direction, so the corrected Green solves its capacitance system by an inner PCG. The outer number of
iterations stays the same under refinement; the inner one grows slowly.

**`example_2D_hertz_contact_graded_grid.py`** presses a rigid cylinder into a layer bonded to a rigid base, which is
periodic in x. A node in contact gets the vertical displacement of the cylinder as a Dirichlet value
(`extra_mask`). An active set finds the contact zone: it releases the nodes that the cylinder would pull and adds
those that penetrate it, until nothing changes. The pressure is the reaction divided by the share of the surface. A
grid graded towards the contact (same number of nodes, `disc.grid.set_grid_deformation`) puts four to five times
more nodes into the contact zone. The script compares the half-width and the peak pressure with Hertz.

**`example_2D_buckling_elastica.py`** compresses a neo-Hookean column, clamped at both ends, by moving its top face
down. The adapted grid bends the column by $W/200$ in its first mode as an imperfection. The solver is a trust-region
Newton method with exact subproblems: a sparse direct solver on the assembled Hessian, with the clamped dofs and the
void-only nodes fixed (`fix_void_nodes=True`, `bc.fixed_unknowns`). Beyond the Euler load the load and the mid
deflection follow Euler's elastica.

**`overview_boundary_conditions.py`** draws one sheet with the face kinds and the void frame, the fixed dofs, the
nodal forces, the solved examples, the CG iterations and eigenvalues of both preconditioners, and the faces of
adapted grids.

## How to run

```bash
python examples/boundary_conditions/example_2D_cantilever.py            # also with mpirun; DEVICE=gpu
python examples/boundary_conditions/example_2D_layer_on_substrate.py    # also with mpirun; DEVICE=gpu
python examples/boundary_conditions/example_3D_clamped_box.py           # also with mpirun; DEVICE=gpu
python examples/boundary_conditions/example_2D_hertz_contact_graded_grid.py    # also with mpirun
python examples/boundary_conditions/example_2D_buckling_elastica.py     # serial, a few minutes, figure and video
python examples/boundary_conditions/overview_boundary_conditions.py     # serial
```

The figures are drawn in serial runs and saved in `figures/<script name>/`.
