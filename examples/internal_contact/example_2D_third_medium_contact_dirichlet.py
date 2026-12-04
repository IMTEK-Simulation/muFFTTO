"""
Third-medium contact in a body held by two grips (Dirichlet conditions)
========================================================================

The same frame with two sticks, third medium and regularization as in
``example_2D_third_medium_contact_mean_strain.py``; only the load differs. There the cell is periodic and loaded by
a mean shear H_10 = -0.4 with a periodic fluctuation. Here the frame is a body with faces: the left and the right face
are clamped to grips, the right grip moves down by 0.4 (the same shear), the top and bottom stay periodic:

    body = domain.Domain([L, L], 'elasticity', boundaries={'left': 'clamped', 'right': 'clamped'}, void_thickness=h)
    bc = disc.boundary_constraints(fix_void_nodes=True)       # both grips; the nodes inside the void frame fixed
    bc.set_prescribed_values(lam * grip)                      # u = (0, -0.4 lam) on the right face

The unknown is the displacement u itself (no mean strain), the state minimizes the same energy

    Pi(u) = int W(F) dx + k_r / 2 int (Hu : Hu - 1/d Lu . Lu) dx,     F = I + grad u,     u = u_D on the grips,

over the free nodes: the gradient and the Hessian are projected on them (Q), the start of an increment is the last
state plus the affine increment of the shear, with the new grip values. The preconditioner is the corrected Green
operator of the solid with the grips (:class:`muFFTTO.preconditioners.CorrectedGreen`; the regularization, much
softer than the solid, is left out of it). The void frame is one pixel wide on the left and right: it has no
material, all its nodes are on the grips or fixed.

The difference to the periodic cell: the walls of the frame are held flat by the grips; in the periodic cell they
may bend (the same fluctuation on the left and the right). The shear force per unit length is the reaction of the
right grip here, <P_yx> there; both scripts print it.

Run:  python example_2D_third_medium_contact_dirichlet.py        (N [32] pixels per side; also with mpirun)
"""
import os
import time

import numpy as np

from muFFTTO import constraints, domain, material_models, microstructure_library, preconditioners, solvers_nonlinear
from muFFTTO import tensor_operations
from muFFTTO.tensor_operations import to_host

# ---- parameters -----------------------------------------------------------------------------------------------------
N = int(os.environ.get('N', 32))                   # pixels per side of the body
L = 1.0                                            # the side of the body
shear = -0.4                                       # the right grip moves by (0, shear L) at the end of the loading
nb_increments = 80
E_solid, poisson = 100.0, 0.3
k_v = 1e-5                                         # the third medium is k_v times softer than the solid
alpha = 1e-6                                       # regularization k_r = alpha L^2 (K + 4/3 G)

body = domain.Domain([L, L], 'elasticity', boundaries={'left': 'clamped', 'right': 'clamped'}, void_thickness=L / N)
disc = domain.Discretization(body, nb_of_pixels_global=(N, N), element_type='bilinear_rectangle')
comm = disc.communicator

# ---- materials: the solid and the third medium in the body, nothing in the void frame --------------------------------
lam_s, mu_s = material_models.get_lame_parameters(E=E_solid, poisson=poisson)
K_s, G_s = material_models.get_bulk_and_shear_modulus(E=E_solid, poisson=poisson)
k_r = alpha * L ** 2 * (K_s + 4.0 / 3.0 * G_s)
in_body = disc.body_pixel_mask()
body_coordinates = (np.asarray(disc.fft.icoords) - np.reshape(disc.body_pixel_offset, (2, 1, 1))) / N
solid = microstructure_library.get_geometry(nb_voxels=disc.nb_of_pixels, microstructure_name='contact_test_geometry_2',
                                            coordinates=body_coordinates) > 0        # per pixel; else third medium
lam_q, mu_q = disc.get_quad_field_scalar(name='lam'), disc.get_quad_field_scalar(name='mu')
lam_q.s[...] = np.where(in_body, np.where(solid, lam_s, k_v * lam_s), 0.0)
mu_q.s[...] = np.where(in_body, np.where(solid, mu_s, k_v * mu_s), 0.0)
material = material_models.NeoHookean(discretization=disc, lam_1qxyz=lam_q, mu_1qxyz=mu_q, name='neo_hooke')
C_solid = material_models.get_elastic_tensor_from_lame(dim=2, lam=lam_s, mu=mu_s)

# ---- the grips -------------------------------------------------------------------------------------------------------
bc = disc.boundary_constraints(fix_void_nodes=True)                 # left and right face clamped, u = 0
right = constraints.face_node_mask(disc, 'right', through_void=True)  # the nodes of the right grip [n, x, y]
grip = np.zeros(disc.unknown_size)
grip[1][right] = shear * L                                          # u_y of the right grip at the end of the loading

# ---- fields ----------------------------------------------------------------------------------------------------------
F = disc.get_displacement_gradient_sized_field(name='F')
P = disc.get_displacement_gradient_sized_field(name='P')
C = disc.get_material_data_size_field_mugrid(name='C')
W = disc.get_quad_field_scalar(name='W')
J = disc.get_quad_field_scalar(name='J')
x_f, v_f, out_f, r_f, z_f = (disc.get_unknown_size_field(name=n) for n in ('x', 'v', 'out', 'r', 'z'))
hessian_q = disc.get_displacement_hessian_size_field(name='hessian_q')
laplacian_q = disc.get_displacement_laplacian_at_quad_field(name='laplacian_q')
work_1, work_2 = disc.get_unknown_size_field(name='work_1'), disc.get_unknown_size_field(name='work_2')
shape = x_f.s.shape
w_q = np.asarray(disc.quadrature_weights)[:, None, None]
sum_all, min_all = disc.mpi_reduction.sum, disc.mpi_reduction.min


def regularization(x, out):
    """out = R x = k_r (H^T W H - 1/d L^T W L) x (fields)"""
    disc.apply_hessian_operator_to_vector_field_mugrid(u_inxyz=x, hess_u_ijkqxyz=hessian_q)
    disc.apply_hessian_operator_transposed_to_vector_field_mugrid(hess_u_ijkqxyz=hessian_q,
                                                                  nodal_field_inxyz=work_1, apply_weights=True)
    disc.apply_laplacian_operator_mugrid(x, laplacian_q)
    disc.apply_laplacian_operator_transposed_mugrid(laplacian_q, work_2, apply_weights=True)
    out.s[...] = k_r * (work_1.s - work_2.s / 2)


def deformation_gradient(x):
    """F = I + grad u for the flat vector x; returns min det F"""
    x_f.s[...] = x.reshape(shape)
    disc.apply_gradient_operator_mugrid(u_inxyz=x_f, grad_u_ijqxyz=F)
    F.s[...] += np.eye(2)[:, :, None, None, None]
    tensor_operations.det2(F, J)
    return float(min_all(np.asarray(J.s.min())))


# ---- the energy, its gradient and its Hessian on the free nodes ------------------------------------------------------
def energy_and_gradient(x, project=True):
    if deformation_gradient(x) <= 0:              # an inverted element: no energy (a finite value, so that the
        return 1e30, np.zeros(x.shape)            # trust region rejects the step and shrinks)
    material.get_energy_density(F, W)
    regularization(x_f, out_f)
    energy = float(sum_all(np.asarray(np.sum(w_q * W.s[0, 0]) + 0.5 * np.vdot(x_f.s, out_f.s))))
    material.get_stress(F, P)
    disc.apply_gradient_transposed_operator_mugrid(gradient_field_ijqxyz=P, div_u_fnxyz=v_f, apply_weights=True)
    v_f.s[...] += out_f.s
    if project:
        bc.apply_free_node_projection(v_f)        # Q grad Pi: the grips do not move in the minimization
    return energy, v_f.s.ravel().copy()


def hessian_product(x, v):
    """Q (G^T W C G + R) Q v with the tangent C at x (computed once per x)"""
    if hessian_product.at is None or not np.array_equal(hessian_product.at, x):
        deformation_gradient(x)
        material.get_algorithmic_tangent(F, C)
        hessian_product.at = x.copy()
    v_f.s[...] = v.reshape(shape)
    bc.apply_free_node_projection(v_f)
    disc.apply_system_matrix_mugrid(material_data_field=C, input_field_inxyz=v_f, output_field_inxyz=out_f,
                                    formulation='finite_strain')
    regularization(v_f, work_2)
    out_f.s[...] += work_2.s
    bc.apply_free_node_projection(out_f)
    return out_f.s.ravel().copy()


hessian_product.at = None

# ---- the preconditioner: the Green operator of the solid held by the grips -------------------------------------------
M = preconditioners.CorrectedGreen(disc, C_solid, bc, formulation='finite_strain')


def precondition(r):
    r_f.s[...] = r.reshape(shape)
    M.apply(r_f, z_f)
    return z_f.s.ravel().copy()


# ---- load increments -------------------------------------------------------------------------------------------------
X = to_host(disc.get_nodal_points_coordinates().s)[0]                     # node positions [n, x, y]
affine = np.zeros(shape)                                                  # the shear: 0 at the left grip, 1 right
affine[1] = shear * L * np.clip((X - disc.body_origin[0]) / L, 0.0, 1.0)


def start_of_increment(u, load, trial):
    """the last state plus the affine increment of the shear, with the grip values of the new load"""
    x_f.s[...] = u.reshape(shape) + (trial - load) * affine
    bc.set_prescribed_values(trial * grip)
    bc.impose_prescribed_values(x_f)
    return x_f.s.ravel().copy()


def grip_force(u):
    """the y-force of the right grip on the body per unit length (the reaction: the gradient at the grip nodes)"""
    energy_and_gradient(u, project=False)
    return float(sum_all(np.asarray(v_f.s[1][right].sum())))


u = np.zeros(int(np.prod(shape)))
load, increment = 0.0, 1.0 / nb_increments
curve = [(0.0, 0.0, 1.0)]                                                 # (load, grip force, min det F)
start = time.time()
while load < 1.0 - 1e-12:
    trial = min(load + increment, 1.0)
    u_start = start_of_increment(u, load, trial)
    admissible = deformation_gradient(u_start) > 0
    if admissible:
        result = solvers_nonlinear.minimize(energy_and_gradient, u_start, method='tr_newton', hessp=hessian_product,
                                            precond=precondition, gtol=1e-4, maxiter=200, inner_tol=1e-6, comm=comm)
    if not admissible or not result.success:
        increment /= 2                                                    # halve the increment and try again
        if increment < 1e-6:
            raise RuntimeError(f'the increment became too small at lam = {load}')
        continue
    u, load = np.asarray(result.x), trial
    increment = min(2 * increment, 1.0 / nb_increments)
    curve.append((load, grip_force(u), deformation_gradient(u)))
    if comm.rank == 0:
        print(f'lam = {load:.4f}  shear = {load * shear:+.4f}  grip force = {curve[-1][1]:+.4e}  '
              f'min det F = {curve[-1][2]:.2e}  Newton {result.nit}, Hessian products {result.nb_hessp}', flush=True)
curve = np.array(curve)
if comm.rank == 0:
    print(f'{time.time() - start:.0f} s, {len(curve) - 1} increments')

# ---- figure (serial): the deformed body, the grip force -------------------------------------------------------------
if comm.size == 1:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    from muFFTTO import visualization_utils

    X_plot = visualization_utils.get_grid_coords_two_dim(disc, physical_coordinates=True)   # [2, Nx + 1, Ny + 1]
    u_nodes = np.pad(u.reshape(shape)[:, 0], ((0, 0), (0, 1), (0, 1)), mode='wrap')        # periodic copies
    x = X_plot + u_nodes - disc.body_origin[:, None, None]                                  # the body from 0 to L
    i0, j0 = disc.body_pixel_offset
    nodes, pixels = np.s_[i0:i0 + N + 1, j0:j0 + N + 1], np.s_[i0:i0 + N, j0:j0 + N]
    fig, (ax_body, ax_curve) = plt.subplots(1, 2, figsize=(10, 4.4))
    ax_body.pcolormesh(x[0][nodes], x[1][nodes], np.where(solid, 1.0, 0.0)[pixels], cmap='Greys', vmin=-0.3,
                       vmax=1.3, edgecolors='0.6', lw=0.2)
    for column in (i0, i0 + N):                                                             # the two grips
        ax_body.plot(x[0][column, j0:j0 + N + 1], x[1][column, j0:j0 + N + 1], color='#f47230', lw=4)
    ax_body.set_aspect('equal')
    ax_body.set_title(f'the body at the shear {load * shear:.3f}\n(orange: the grips, grey: solid, white: third '
                      'medium)', fontsize=9)
    ax_curve.plot(-curve[:, 0] * shear, -curve[:, 1], 'o-', ms=3, color='#257de0')
    ax_curve.set_xlabel('displacement of the right grip -u_y / L')
    ax_curve.set_ylabel('shear force per unit length (grip reaction)')
    ax_curve.set_title('the sticks touch: the body stiffens', fontsize=9)
    ax_curve.grid(color='#e7e7e7', lw=0.6)
    fig.tight_layout()
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures',
                          os.path.splitext(os.path.basename(__file__))[0])
    os.makedirs(folder, exist_ok=True)
    fig.savefig(os.path.join(folder, 'third_medium_contact.png'), dpi=150)
    print(f'figure: {os.path.join(folder, "third_medium_contact.png")}')
