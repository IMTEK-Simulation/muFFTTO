"""
The five preconditioners of muFFTTO on an adapted grid.

A stiff circular inclusion (100 times stiffer than the matrix) on an interface-fitted grid of 64 x 64 pixels
(method of Zecevic et al., :mod:`muFFTTO.grid_adaptation`). The system matrix is that of the physical grid; on the
regular grid, where the unknowns live, it reads

    K = B^T W C~ B      with the pulled-back tangent  C~ = J F^-1 C F^-T      (see muFFTTO.grids)

Every preconditioner below solves the same cell problems; they differ in what they take from the grid:

* Green         the reference stiffness of the regular grid (it must be the same in every pixel, so the FFT
                diagonalises it); it does not see the grid
* Jacobi        the diagonal of the physical K
* Green-Jacobi  Green with the identity reference, scaled by the diagonal of the physical K
* Dual          Green, the stiffness of the regular grid with the dual material C_ref S~ C_ref, Green again; S~ is
                the pulled-back compliance F^T C^-1 F / J (for F = I the dual material C_ref C^-1 C_ref)
* multigrid     V-cycle whose fine level is K itself (regular-grid stencils with C~), coarse levels regular grids
                with C~ averaged over the fine pixels

The material is ``s(x) C_ref`` (a ScaledMaterial), the form the dual preconditioner and the multigrid take: ``C_ref``
is the tangent of the stiff inclusion and ``s`` its relative stiffness (1 in the inclusion, 1/100 in the matrix).

The script prints the CG iterations of each preconditioner for the three unit strains and checks that all give the
same effective stiffness.

Run:  python example_2D_adapted_grid_preconditioners.py      (also with mpirun)
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import numpy as np  # noqa: E402

from muFFTTO import domain, grid_adaptation, material_models, multigrid, preconditioners, solvers  # noqa: E402
from muFFTTO.material_data import ScaledMaterial  # noqa: E402

nb_pixels = (64, 64)
contrast = 100.0                                         # stiffness of the inclusion / stiffness of the matrix
formulation = 'small_strain'

cell = domain.PeriodicUnitCell(domain_size=[1.0, 1.0], problem_type='elasticity')
disc = domain.Discretization(cell, nb_of_pixels_global=nb_pixels, element_type='bilinear_rectangle', grid='adapted')
rank = disc.communicator.rank
xp = np if disc.device == 'cpu' else __import__('cupy')

# 1. the grid: fitted to the circle, one phase per pixel (1: inclusion, 0: matrix)
x, phase = grid_adaptation.zecevic(disc, geometry='circle_inclusion', verbose=False)
disc.grid.set_grid_deformation(x, phase=phase)
if rank == 0:
    print(f'adapted grid {nb_pixels[0]} x {nb_pixels[1]}: J = det F between {disc.grid.min_J:.3f} and '
          f'{disc.grid.max_J:.3f}')

# 2. the material s(x) C_ref: C_ref of the inclusion, s per quadrature point
K_inclusion, G_inclusion = material_models.get_bulk_and_shear_modulus(E=contrast, poisson=0.3)
C_ref = material_models.get_elastic_material_tensor(dim=2, K=K_inclusion, mu=G_inclusion, kind='linear')
scale = disc.get_quad_field_scalar(name='relative_stiffness')
scale.s[0, 0] = xp.where(disc.grid.phase == 1, 1.0, 1.0 / contrast)[np.newaxis]
C = ScaledMaterial([(scale, C_ref)])

# 3. the five preconditioners
mg = multigrid.Multigrid(disc, C_ref)          # V(2, 2)-cycle; on the adapted grid its levels hold C~
mg.scale.s[...] = scale.s
mg.setup()                                     # after every change of the scale (or of the grid)
preconditioner = {
    'Green': preconditioners.Green(disc, C_ref, formulation=formulation),
    'Jacobi': preconditioners.Jacobi(disc, C, formulation=formulation),
    'Green-Jacobi': preconditioners.GreenJacobi(disc, preconditioners.isotropic_identity(2), C,
                                                formulation=formulation),
    'Dual': preconditioners.Dual(disc, C_ref, C, formulation=formulation),
    'multigrid': mg,
}


# 4. the cell problems K u = -B^T W C E for the unit strains, then <sigma>
def K_fun(u, Ku):                                # the system matrix of the physical grid
    disc.apply_system_matrix_mugrid(C, u, Ku, formulation=formulation)


E_field = disc.get_gradient_size_field(name='macro_strain')
rhs = disc.get_unknown_size_field(name='rhs')
u = disc.get_unknown_size_field(name='displacement_fluctuation')
C_eff = {}
for name, M in preconditioner.items():
    C_eff[name] = np.zeros((2, 2, 2, 2))
    iterations = []
    for k, l in ((0, 0), (1, 1), (0, 1)):
        E = np.zeros((2, 2))
        E[k, l] = E[l, k] = 1.0
        disc.get_macro_gradient_field_mugrid(E, E_field)
        disc.get_rhs_mugrid(C, E_field, rhs)
        u.s[...] = 0.0
        _, info = solvers.conjugate_gradients(disc.communicator, disc.field_collection, K_fun, rhs, u, M.apply,
                                              tol=1e-10, maxiter=5000)
        iterations.append(info['iterations'])
        C_eff[name][:, :, k, l] = C_eff[name][:, :, l, k] = disc.get_homogenized_stress_mugrid(
            C, u, E_field, formulation=formulation)
    if rank == 0:
        print(f'{name:13s} CG iterations {iterations}')

if rank == 0:
    reference = C_eff['Green']
    print('effective stiffness (Voigt, Green):\n'
          + np.array2string(material_models.compute_Voigt_notation_4order(reference),
                            formatter={'float_kind': lambda value: f'{value:0.8f}'}))
    for name, C_name in C_eff.items():
        difference = np.max(np.abs(C_name - reference)) / np.max(np.abs(reference))
        print(f'{name:13s} relative difference to Green {difference:.1e}')
        assert difference < 1e-7
