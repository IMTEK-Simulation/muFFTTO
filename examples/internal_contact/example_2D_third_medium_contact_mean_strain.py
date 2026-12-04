"""
Third-medium contact in a periodic cell, loaded by a mean shear
================================================================

The cell (``contact_test_geometry_2``): a solid square frame around a cavity with two sticks, one from the left wall
and one from the right wall; they overlap in x with a gap of 0.1 between them. When the cell is sheared, the sticks
move towards each other and touch. The contact is not detected: the cavity is filled with a third medium, the same
neo-Hookean material k_v = 1e-5 times softer. It carries nothing while the gap is open; when the gap closes it is
compressed towards det F = 0, its ln J terms blow up and it transmits the contact pressure. A regularization of the
curvature of the displacement (the HuHu-LuLu term) keeps the soft medium from forming spurious modes.

Load (this script): the mean of the deformation gradient, F_bar = I + lam H with H_10 = -0.4 (the right side of the
cell moves down by 0.4 relative to the left side), the fluctuation u~ periodic. For every lam the state minimizes

    Pi(u~) = int W(F) dx + k_r / 2 int (Hu~ : Hu~ - 1/d Lu~ . Lu~) dx,     F = I + lam H + grad u~,

    W(F) = lam_L / 2 (ln J)^2 + mu / 2 (F : F - d) - mu ln J        (neo-Hooke, NeoHookean),

    grad Pi = G^T W P + R u~,     hess Pi = G^T W C G + R,     R = k_r (H^T W H - 1/d L^T W L).

The companion script ``example_2D_third_medium_contact_dirichlet.py`` applies the same shear by grips instead: the
left and right faces of the frame are clamped, the right one is moved down. Both scripts print the shear force per
unit length that the cell transmits, <P_yx> here and the reaction of the right grip there.

Solver: trust-region Newton with an inner preconditioned CG (NuMPI ``tr_newton_bounded``), the Hessian applied as
a product, the Green operator of the solid plus the regularization as the preconditioner. The load grows in
increments; an increment whose start inverts an element (the compressed third medium), or that does not converge, is
halved. On 32 x 32 pixels the third medium between the sticks is squeezed flat (det F ~ 1e-3) near H_10 = -0.44:
beyond, no increment converges (a finer grid or a stronger regularization goes further).

Run:  python example_2D_third_medium_contact_mean_strain.py        (N [32] pixels per side; also with mpirun)
"""
import os
import time

import numpy as np

from muFFTTO import domain, material_models, microstructure_library, preconditioners, solvers_nonlinear
from muFFTTO import tensor_operations
from muFFTTO.tensor_operations import to_host

# ---- parameters -----------------------------------------------------------------------------------------------------
N = int(os.environ.get('N', 32))                   # pixels per side
L = 1.0                                            # the side of the cell
shear = -0.4                                       # H_10 at the end of the loading
nb_increments = 80
E_solid, poisson = 100.0, 0.3
k_v = 1e-5                                         # the third medium is k_v times softer than the solid
alpha = 1e-6                                       # regularization k_r = alpha L^2 (K + 4/3 G)

cell = domain.PeriodicUnitCell(domain_size=[L, L], problem_type='elasticity')
disc = domain.Discretization(cell, nb_of_pixels_global=(N, N), element_type='bilinear_rectangle')
comm = disc.communicator

# ---- materials: the solid and the third medium ----------------------------------------------------------------------
lam_s, mu_s = material_models.get_lame_parameters(E=E_solid, poisson=poisson)
K_s, G_s = material_models.get_bulk_and_shear_modulus(E=E_solid, poisson=poisson)
k_r = alpha * L ** 2 * (K_s + 4.0 / 3.0 * G_s)
solid = microstructure_library.get_geometry(nb_voxels=disc.nb_of_pixels, microstructure_name='contact_test_geometry_2',
                                            coordinates=disc.fft.coords) > 0          # per pixel; else third medium
lam_q, mu_q = disc.get_quad_field_scalar(name='lam'), disc.get_quad_field_scalar(name='mu')
lam_q.s[...] = np.where(solid, lam_s, k_v * lam_s)
mu_q.s[...] = np.where(solid, mu_s, k_v * mu_s)
material = material_models.NeoHookean(discretization=disc, lam_1qxyz=lam_q, mu_1qxyz=mu_q, name='neo_hooke')
C_solid = material_models.get_elastic_tensor_from_lame(dim=2, lam=lam_s, mu=mu_s)

# ---- fields ----------------------------------------------------------------------------------------------------------
H = np.zeros((2, 2))
H[1, 0] = shear
macro = disc.get_gradient_size_field(name='macro')                 # H at the quadrature points
disc.get_macro_gradient_field_mugrid(macro_gradient_ij=H, macro_gradient_field_ijqxyz=macro)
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


def deformation_gradient(x, load):
    """F = I + load H + grad u~ for the flat vector x; returns min det F"""
    x_f.s[...] = x.reshape(shape)
    disc.apply_gradient_operator_mugrid(u_inxyz=x_f, grad_u_ijqxyz=F)
    F.s[...] += load * macro.s + np.eye(2)[:, :, None, None, None]
    tensor_operations.det2(F, J)
    return float(min_all(np.asarray(J.s.min())))


# ---- the energy, its gradient and its Hessian ------------------------------------------------------------------------
def energy_and_gradient(x, load):
    if deformation_gradient(x, load) <= 0:        # an inverted element: no energy (a finite value, so that the
        return 1e30, np.zeros(x.shape)            # trust region rejects the step and shrinks)
    material.get_energy_density(F, W)
    regularization(x_f, out_f)
    energy = float(sum_all(np.asarray(np.sum(w_q * W.s[0, 0]) + 0.5 * np.vdot(x_f.s, out_f.s))))
    material.get_stress(F, P)
    disc.apply_gradient_transposed_operator_mugrid(gradient_field_ijqxyz=P, div_u_fnxyz=v_f, apply_weights=True)
    return energy, (v_f.s + out_f.s).ravel()


def hessian_product(x, v, load):
    """(G^T W C G + R) v with the tangent C at x (computed once per x: the inner CG calls this with the same x)"""
    if hessian_product.at is None or not np.array_equal(hessian_product.at, x):
        deformation_gradient(x, load)
        material.get_algorithmic_tangent(F, C)
        hessian_product.at = x.copy()
    v_f.s[...] = v.reshape(shape)
    disc.apply_system_matrix_mugrid(material_data_field=C, input_field_inxyz=v_f, output_field_inxyz=out_f,
                                    formulation='finite_strain')
    regularization(v_f, work_2)
    return (out_f.s + work_2.s).ravel()


hessian_product.at = None


# ---- the preconditioner: the Green operator of the solid plus the regularization -------------------------------------
def reference_operator(input_field_inxyz, output_field_inxyz):
    disc.apply_system_matrix_mugrid(material_data_field=C_solid, input_field_inxyz=input_field_inxyz,
                                    output_field_inxyz=output_field_inxyz, formulation='finite_strain')
    regularization(input_field_inxyz, work_2)
    output_field_inxyz.s[...] += work_2.s


M = preconditioners.Green(disc, operator=reference_operator, name='green_tmc')


def precondition(r):
    r_f.s[...] = r.reshape(shape)
    M.apply(r_f, z_f)
    return z_f.s.ravel().copy()


# ---- load increments -------------------------------------------------------------------------------------------------
def mean_shear_stress():
    """<P_yx>: the shear force per unit length that the cell transmits"""
    return float(disc.integrate_over_cell(to_host(P.s))[1, 0]) / L ** 2


u = np.zeros(int(np.prod(shape)))
load, increment = 0.0, 1.0 / nb_increments
curve = [(0.0, 0.0, 1.0)]                                          # (load, <P_yx>, min det F)
start = time.time()
while load < 1.0 - 1e-12:
    trial = min(load + increment, 1.0)
    admissible = deformation_gradient(u, trial) > 0                # the start: the last state under the new load
    if admissible:
        result = solvers_nonlinear.minimize(lambda x: energy_and_gradient(x, trial), u, method='tr_newton',
                                            hessp=lambda x, v: hessian_product(x, v, trial), precond=precondition,
                                            gtol=1e-4, maxiter=200, inner_tol=1e-6, comm=comm)
    if not admissible or not result.success:
        increment /= 2                                             # halve the increment and try again
        if increment < 1e-6:
            raise RuntimeError(f'the increment became too small at lam = {load}')
        continue
    u, load = np.asarray(result.x), trial
    increment = min(2 * increment, 1.0 / nb_increments)
    det_min = deformation_gradient(u, load)
    material.get_stress(F, P)
    curve.append((load, mean_shear_stress(), det_min))
    if comm.rank == 0:
        print(f'lam = {load:.4f}  H_10 = {load * shear:+.4f}  <P_yx> = {curve[-1][1]:+.4e}  '
              f'min det F = {det_min:.2e}  Newton {result.nit}, Hessian products {result.nb_hessp}', flush=True)
curve = np.array(curve)
if comm.rank == 0:
    print(f'{time.time() - start:.0f} s, {len(curve) - 1} increments')

# ---- figure (serial): the deformed cell, the shear force -----------------------------------------------------------
if comm.size == 1:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    from muFFTTO import visualization_utils

    X = visualization_utils.get_grid_coords_two_dim(disc, physical_coordinates=True)        # [2, N + 1, N + 1]
    u_nodes = np.pad(u.reshape(shape)[:, 0], ((0, 0), (0, 1), (0, 1)), mode='wrap')         # periodic copies
    x = X + np.einsum('ij,j...->i...', load * H, X) + u_nodes
    fig, (ax_cell, ax_curve) = plt.subplots(1, 2, figsize=(10, 4.4))
    ax_cell.pcolormesh(x[0], x[1], np.where(solid, 1.0, 0.0), cmap='Greys', vmin=-0.3, vmax=1.3, edgecolors='0.6',
                       lw=0.2)
    ax_cell.set_aspect('equal')
    ax_cell.set_title(f'the cell at H_10 = {load * shear:.3f} (grey: solid, white: third medium)', fontsize=9)
    ax_curve.plot(-curve[:, 0] * shear, -curve[:, 1], 'o-', ms=3, color='#257de0')
    ax_curve.set_xlabel('shear -H_10')
    ax_curve.set_ylabel('shear force per unit length -<P_yx>')
    ax_curve.set_title('the sticks touch: the cell stiffens', fontsize=9)
    ax_curve.grid(color='#e7e7e7', lw=0.6)
    fig.tight_layout()
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures',
                          os.path.splitext(os.path.basename(__file__))[0])
    os.makedirs(folder, exist_ok=True)
    fig.savefig(os.path.join(folder, 'third_medium_contact.png'), dpi=150)
    print(f'figure: {os.path.join(folder, "third_medium_contact.png")}')
