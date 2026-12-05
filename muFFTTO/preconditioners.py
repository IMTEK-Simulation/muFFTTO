"""
Preconditioners for :func:`muFFTTO.solvers.conjugate_gradients`.

Every preconditioner is a callable ``P(r, z)`` (``z = M r``, both muGrid fields of the unknown size of the
discretization) and has the method ``apply(r, z)``:

* :class:`Green` -- reference-material (Green) preconditioner ``G = K_ref^+`` of a homogeneous reference material
  ``C_ref``: block-diagonal in Fourier space. One node per pixel: muGrid's ``BlockFourierPreconditioner``, assembled
  from the impulse response of muFFTTO's ``K_ref`` (works for every element and formulation). Several nodes per pixel
  (e.g. biquadratic) or a regular ``K_ref`` (``invert_zero_mode``): muFFTTO's block inverse (:func:`green_symbol`,
  applied by :func:`apply_green_symbol`).
* :class:`Jacobi` -- ``D^-1``, ``D = diag(K)`` (void entries, ``D = 0``, count as 1; :func:`jacobi_diagonal`, from
  :func:`jacobi_inverse_sqrt`).
* :class:`GreenJacobi` -- ``D^-1/2 G D^-1/2`` (muGrid's ``GreenJacobiPreconditioner``); the usual reference is
  ``2 mu I_sym`` (:func:`isotropic_identity`): the Jacobi diagonal carries the local magnitude.
* :class:`Dual` -- the dual preconditioner ``G K(C_ref C^-1 C_ref) G``: Green applied before and after the stiffness
  of the dual material ``C_ref C(x)^-1 C_ref`` (:func:`dual_material`), with ``C_ref`` the stiff (solid) tangent.
* :class:`CorrectedGreen` -- with prescribed dofs (clamped faces): the Green preconditioner of the constrained
  reference problem, ``(Q K_ref Q)^-1`` on the free dofs (capacitance matrix of the fixed dofs, solved by an FFT
  over clamped planes, dense, or by an inner CG).
* The geometric multigrid (V-cycle) is :class:`muFFTTO.multigrid.Multigrid`.

Adapted grids (:mod:`muFFTTO.grids`): the system matrix is ``K = B^T W C~ B`` on the regular grid with the
pulled-back tangent ``C~ = J F^-1 C F^-T``. The Green operator is built on the regular grid (it must be the same in
every pixel); the Jacobi diagonal is that of the system matrix on the physical grid, so Green-Jacobi sees the grid
through its diagonal; the dual material is the dual of ``C~``, ``C_ref S~ C_ref`` with the pulled-back compliance
``S~ = F^T C^-1 F / J``, and the dual stiffness is applied on the regular grid.

Material updates: :meth:`Jacobi.update`, :meth:`GreenJacobi.update` recompute the diagonal for a new material; the
dual material of a :class:`muFFTTO.material_data.ScaledMaterial` follows its scale field (nothing to update), a full field
is recomputed with :meth:`Dual.update`. After :meth:`muFFTTO.grids.AdaptedGrid.set_grid_deformation` call ``update``
of every Jacobi, Green-Jacobi and Dual preconditioner (the Green operator does not change).

Give every preconditioner that has to coexist on one discretization its own ``name``: the names select the work
fields.
"""
import numpy as np
from muGrid import Preconditioners as mugrid_preconditioners

from . import tensor_operations
from .material_data import ScaledMaterial


# ---------------------------------------------------------------------------------------------- the building blocks
# The Fourier blocks of the Green operator and the Jacobi diagonal, computed from the operators of the discretization.

def green_symbol(discretization, reference_material=None, formulation=None, operator=None, invert_zero_mode=False,
                 name='green_symbol'):
    """The Fourier blocks ``[K_ref_hat(k)]^-1`` of the Green preconditioner ``G = K_ref^-1`` (its symbol).

    Parameters
    ----------
    discretization : muFFTTO.discretization.Discretization
    reference_material : ndarray or muGrid Field
        Homogeneous reference material: a single tensor ([d, d] for conductivity, [d, d, d, d] for elasticity) or a
        constant field.
    formulation : str, optional
        Passed to :meth:`~muFFTTO.discretization.Discretization.apply_system_matrix_mugrid` (``'small_strain'`` ->
        symmetrised gradient).
    operator : callable, optional
        Custom linear operator ``operator(input_field_inxyz=..., output_field_inxyz=...)`` to use instead of the
        reference stiffness ``K_ref``. Must be translation invariant (same stencil in every pixel) for the
        construction to be valid.
    invert_zero_mode : bool, optional
        Also invert the zero-frequency block ``K_ref_hat(0)`` (one node per pixel). Use it when the reference operator
        is regular, e.g. ``K_ref = B^T W B + c N^T W N`` with a mass (reaction) term ``c > 0``. Default ``False``:
        ``K_ref_hat(0)`` is singular for a pure stiffness operator and is set to zero.
    name : str, optional
        Name of the returned field. A second call with the same name reuses (overwrites) the same field, so give
        every preconditioner that has to coexist on one discretization its own name.

    Returns
    -------
    symbol_ininqks : muGrid complex Field [f, n, f, n, k_x, k_y, (k_z)]
        Field ``name``: for every wave vector ``k`` the inverse of the (``f*n`` x ``f*n``) block ``K_ref_hat(k)``;
        applied by :func:`apply_green_symbol`.

    Notes
    -----
    For a homogeneous material ``K_ref = B^T W C_ref B`` is a block-circulant matrix (the same stencil in every
    pixel), so the FFT block-diagonalises it: ``K_ref_hat(k)`` is a small dense matrix coupling the ``f*n`` dofs of
    one pixel. Its columns are obtained as the FFT of the response ``K_ref e_{f,n}`` to a unit impulse placed at dof
    ``(f, n)`` of the pixel at the origin. Inverting every block gives the preconditioner
    ``M^{-1} = F^{-1} [K_ref_hat]^{-1} F``.

    On an adapted grid (:mod:`muFFTTO.grids`) ``K_ref`` is the operator of the regular grid
    (:meth:`~muFFTTO.discretization.Discretization.regular_grid`): only that one is the same in every pixel.

    The zero-frequency block ``k = 0`` is singular (rigid body translations / constant temperature are in the null
    space of a periodic problem). For one node per pixel it is set to zero (it is zero only up to round-off
    ``|C_ref| eps``, which for a large reference would make ``G`` asymmetric and indefinite), so the preconditioner
    annihilates the mean; for several nodes per pixel its pseudo-inverse is used. The rank that owns the pixel at the
    origin (``fft.icoords``) places the impulse; the rank whose Fourier subdomain holds ``k = 0``
    (``fft.ifftfreq``) treats that block specially. The impulse response computation is collective (ghost exchange,
    FFT).
    """
    d = discretization
    if operator is None:
        d.assert_material_symmetry(reference_material, minor=np.all(formulation == 'small_strain'),
                                   name='reference material of the Green preconditioner')
    nb_dofs_per_voxel = d.nb_nodes_per_pixel * d.cell.unknown_shape[0]
    unit_impulse_inxyz = d.get_unknown_size_field(name='unit_impulse')
    unit_impulse_response_inxyz = d.get_unknown_size_field(name='unit_impulse_response')
    symbol_ininqks = d.ffield_collection.complex_field(name=name,
                                                       components=(*d.unknown_size[:2] + d.unknown_size[:1],),
                                                       sub_pt='nodal_points')
    unit_impulse_response_inqks = d.ffield_collection.complex_field(name='unit_impulse_response_inqks',
                                                                    components=(d.unknown_size[0],),
                                                                    sub_pt='nodal_points')
    # the columns of K_ref_hat(k): the FFT of the response to a unit impulse on every dof (f, n) of the pixel at the
    # origin, stored as symbol[f, n, :, :, k] (the first index pair = the impulse dof)
    for impulse_position in np.ndindex(unit_impulse_inxyz.s.shape[0:2]):
        unit_impulse_inxyz.sg.fill(0)
        if np.any(np.all(d.fft.icoords == 0, axis=0)):       # this rank owns the pixel at the origin
            unit_impulse_inxyz.s[impulse_position + (0,) * (unit_impulse_inxyz.s.ndim - 2)] = 1
        unit_impulse_response_inxyz.sg.fill(0)
        with d.regular_grid():   # K_ref of the regular grid (the same in every pixel), also on adapted grids
            if operator is None:
                d.apply_system_matrix_mugrid(material_data_field=reference_material,
                                             input_field_inxyz=unit_impulse_inxyz,
                                             output_field_inxyz=unit_impulse_response_inxyz, formulation=formulation)
            else:
                operator(input_field_inxyz=unit_impulse_inxyz, output_field_inxyz=unit_impulse_response_inxyz)
        d.fft.communicate_ghosts(unit_impulse_response_inxyz)
        d.fft.fft(unit_impulse_response_inxyz, unit_impulse_response_inqks)
        symbol_ininqks.s[impulse_position] = np.copy(unit_impulse_response_inqks.s[...])

    # invert the (f n) x (f n) block of every wave vector, as a batch [N, f n, f n] (transpose gives a view: the
    # inversion in place updates the reshaped blocks, which are written back at the end)
    original_shape_ininqks = symbol_ininqks.s.shape
    G_batch = symbol_ininqks.s.reshape(nb_dofs_per_voxel, nb_dofs_per_voxel, -1).transpose(2, 0, 1)
    zero = _zero_frequency_index(d)
    if zero is None or (invert_zero_mode and d.nb_nodes_per_pixel == 1):
        G_batch[0:, ...] = np.linalg.inv(G_batch[0:, ...])
    elif d.nb_nodes_per_pixel == 1:
        # this rank has the zero mode: K_hat(0) is singular -> do not invert it, and set it to exactly zero: it is
        # only zero up to round-off ~ |C_ref| eps, which for a large reference (e.g. E = 1e10) is orders of magnitude
        # above the inverted blocks ~ 1/|C_ref| and makes G asymmetric and indefinite
        others = np.arange(G_batch.shape[0]) != zero
        G_batch[others] = np.linalg.inv(G_batch[others])
        G_batch[zero] = 0.0
    else:
        # several nodes per pixel: K_hat(0) is singular but not zero (relative motion of the sub-nodes is resisted)
        # -> pseudo-inverse
        others = np.arange(G_batch.shape[0]) != zero
        G_batch[zero] = np.linalg.pinv(G_batch[zero], rcond=1e-8)
        G_batch[others] = np.linalg.inv(G_batch[others])
    symbol_ininqks.s[...] = G_batch.transpose(1, 2, 0).reshape(original_shape_ininqks)
    return symbol_ininqks


def _zero_frequency_index(discretization):
    """The place of ``k = 0`` in the flattened local Fourier subdomain, or None if another MPI rank holds it."""
    frequency = np.asarray(tensor_operations.to_host(discretization.fft.ifftfreq))
    zero = np.flatnonzero(np.all(frequency == 0, axis=0).ravel())
    return int(zero[0]) if zero.size else None


def apply_green_symbol(discretization, symbol, r, z):
    """``z = G r = F^-1 [G_hat(k) r_hat(k)]``, the Green operator of :func:`green_symbol`.

    Parameters
    ----------
    discretization : muFFTTO.discretization.Discretization
    symbol : muGrid Field [f, n, f, n, k_x, k_y, (k_z)]
        The Fourier blocks from :func:`green_symbol`.
    r : muGrid Field [f, n, x, y, (z)]
    z : muGrid Field [f, n, x, y, (z)]
        Overwritten.

    Notes
    -----
    :func:`green_symbol` stores the response to the impulse dof ``(c, d)`` in ``G[c, d, a, b]``, hence the
    contraction ``'cdab...,cd...->ab...'`` (``z_hat_ab = sum_cd G_cdab r_hat_cd``). The FFT pair is unnormalised, so
    the result is multiplied by ``fft.normalisation`` (= 1/N_total). Collective MPI operation (parallel FFT).
    """
    if isinstance(r, np.ndarray):
        raise TypeError("apply_green_symbol does not support ndarray")
    d = discretization
    r_hat = d.ffield_collection.complex_field(name='temp_F_nodal_field_in_apply_preconditioner_fnxyz',
                                              components=(*d.cell.unknown_shape,), sub_pt='nodal_points')
    d.fft.fft(r, r_hat)
    r_hat.s[...] = np.einsum('cdab...,cd...->ab...', symbol.s, r_hat.s)
    d.fft.ifft(r_hat, z)
    z.s[...] *= d.fft.normalisation


def jacobi_inverse_sqrt(discretization, material=None, formulation=None, operator=None, name='jacobi_inverse_sqrt',
                        zero_threshold=1.0):
    """``diag(K)^-1/2`` of the system matrix, matrix-free by Dirac combs.

    Parameters
    ----------
    discretization : muFFTTO.discretization.Discretization
    material : muGrid Field, optional
        Material tangent; ``K`` is then the linear system matrix
        (:meth:`~muFFTTO.discretization.Discretization.apply_system_matrix_mugrid`).
    formulation : str, optional
        Passed to the system matrix.
    operator : callable, optional
        Custom linear operator ``operator(input_field_inxyz=..., output_field_inxyz=...)`` whose diagonal is computed
        instead (takes precedence over ``material``), e.g. the system matrix of an explicit stress function
        (:meth:`~muFFTTO.discretization.Discretization.apply_system_matrix_mugrid_explicit_stress`). Its stencil must
        couple only nearest-neighbour pixels.
    name : str, optional
        Name of the returned field. A second call with the same name reuses (overwrites) the same field.
    zero_threshold : float, optional
        Stored where the diagonal entry is exactly zero (e.g. void pixels); default 1.

    Returns
    -------
    inverse_sqrt_inxyz : muGrid Field [f, n, x, y, (z)]
        Field ``name`` with ``1 / sqrt(K_ii)``, to be used as a symmetric (split) scaling ``D^-1/2 K D^-1/2``.

    Notes
    -----
    The stencil of ``K`` for nearest-neighbour elements couples a node only with nodes at distance <= 1 pixel. Hence a
    "Dirac comb" with ones on every second pixel in each direction (one colour of a ``2^d``-colouring) and on one
    component ``f`` returns, at the comb points, exactly the diagonal entries ``K_ii``: all other impulses are >= 2
    pixels away. ``f * 2^d`` operator applications give the full diagonal. With several nodes per pixel (e.g. Q2)
    this is repeated for every nodal sub-point ``n``: two nodes are coupled only if they share an element, i.e. if
    their pixels are at most one pixel apart, so the same colouring isolates the diagonal (``f * n * 2^d``
    applications). Requires even grid sizes for the colouring to be periodic.
    """
    d = discretization
    if operator is None and material is None:
        raise ValueError('jacobi_inverse_sqrt needs a material or an operator')
    inverse_sqrt_inxyz = d.get_unknown_size_field(name=name)
    dirac_comb_inxyz = d.get_unknown_size_field(name='jacobi_dirac_comb_inxyz_temporary')
    dirac_comb_response_inxyz = d.get_unknown_size_field(name='jacobi_dirac_comb_response_inxyz_temporary')
    for f_i in range(d.cell.unknown_shape[0]):
        for n_i in range(d.nb_nodes_per_pixel):
            for colour in np.ndindex(*(2,) * d.domain_dimension):
                comb = (f_i, n_i) + tuple(slice(c, None, 2) for c in colour)     # every second pixel per direction
                dirac_comb_inxyz.s.fill(0)
                dirac_comb_inxyz.s[comb] = 1.0
                if operator is not None:
                    operator(input_field_inxyz=dirac_comb_inxyz, output_field_inxyz=dirac_comb_response_inxyz)
                else:
                    d.apply_system_matrix_mugrid(material_data_field=material, input_field_inxyz=dirac_comb_inxyz,
                                                 output_field_inxyz=dirac_comb_response_inxyz,
                                                 formulation=formulation)
                # at the comb points the response equals K_ii -> store 1/sqrt(K_ii)
                # (np.where evaluates both branches: zero entries may emit a divide warning)
                inverse_sqrt_inxyz.s[comb] = np.where(dirac_comb_response_inxyz.s[comb] != 0.,
                                                      1 / np.sqrt(dirac_comb_response_inxyz.s[comb]), zero_threshold)
    return inverse_sqrt_inxyz


class Green(mugrid_preconditioners.Preconditioner):
    """
    Green (reference-material) preconditioner ``z = K_ref^+ r``.

    Parameters
    ----------
    discretization : muFFTTO.discretization.Discretization
    reference_material : ndarray
        Homogeneous reference tangent, ``[d, d, d, d]`` (elasticity) or ``[d, d]`` (conductivity).
    formulation : str, optional
        ``'small_strain'`` for elasticity with the symmetrised gradient (as for the system matrix).
    name : str
        Prefix of the work fields.
    invert_zero_mode : bool
        Invert the zero-frequency block too (a regular ``K_ref``, e.g. with a mass term; muFFTTO's block route).
    operator : callable, optional
        ``operator(input_field_inxyz=..., output_field_inxyz=...)``: a translation-invariant reference operator
        instead of the stiffness of ``reference_material`` (e.g. the damage operator of phase-field fracture,
        diffusion + reaction, with ``invert_zero_mode=True``).
    """

    def __init__(self, discretization, reference_material=None, formulation=None, name='green',
                 invert_zero_mode=False, operator=None):
        self.discretization = discretization
        self.reference_material = reference_material
        self.formulation = formulation
        self.name = name
        self.operator = operator
        if discretization.nb_nodes_per_pixel == 1 and not invert_zero_mode:
            self._symbol = None
            self._mugrid = mugrid_preconditioners.make_reference_stiffness_preconditioner(
                discretization.fft, apply_reference_stiffness=self._reference_stiffness(),
                nb_components=int(discretization.unknown_size[0]), name=name)
        else:
            self._mugrid = None
            self._symbol = green_symbol(discretization, reference_material, formulation=formulation,
                                        operator=operator, invert_zero_mode=invert_zero_mode, name=name)

    def _reference_stiffness(self):
        """``f = K_ref u`` for muGrid's impulse response (its fields are copied into muFFTTO's: setup only)."""
        d = self.discretization
        u_work = d.get_unknown_size_field(name=f'{self.name}-impulse-u')
        f_work = d.get_unknown_size_field(name=f'{self.name}-impulse-f')

        def apply(u, f):
            u_work.s[...] = u.s.reshape(u_work.s.shape)
            with d.regular_grid():      # K_ref of the regular grid (the same in every pixel), also on adapted grids
                if self.operator is not None:
                    self.operator(input_field_inxyz=u_work, output_field_inxyz=f_work)
                else:
                    d.apply_system_matrix_mugrid(material_data_field=self.reference_material, input_field_inxyz=u_work,
                                                 output_field_inxyz=f_work, formulation=self.formulation)
            f.s[...] = f_work.s.reshape(f.s.shape)
        return apply

    def apply(self, r, z):
        if self._mugrid is not None:
            self._mugrid.apply(r, z)
        else:
            apply_green_symbol(self.discretization, self._symbol, r, z)


def jacobi_diagonal(discretization, material, formulation=None, name='jacobi-diagonal'):
    """``diag(K)`` of the system matrix with ``material`` (muFFTTO's Dirac combs), as a field of the unknown size.
    Void entries (``K_ii = 0``) are returned as 1."""
    inverse_sqrt = jacobi_inverse_sqrt(discretization, material=material, formulation=formulation,
                                       name=f'{name}-inverse-sqrt')
    diagonal = discretization.get_unknown_size_field(name=name)
    diagonal.s[...] = 1.0 / inverse_sqrt.s ** 2
    return diagonal


class Jacobi(mugrid_preconditioners.Preconditioner):
    """Jacobi preconditioner ``z = D^-1 r``, ``D = diag(K)`` of the system matrix with ``material``."""

    def __init__(self, discretization, material, formulation=None, name='jacobi'):
        self.discretization = discretization
        self.formulation = formulation
        self.name = name
        self.update(material)

    def update(self, material):
        """Recompute the diagonal for a new material."""
        self.diagonal = jacobi_diagonal(self.discretization, material, self.formulation, name=f'{self.name}-diagonal')

    def apply(self, r, z):
        z.s[...] = r.s / self.diagonal.s


class GreenJacobi(mugrid_preconditioners.Preconditioner):
    """
    Green-Jacobi preconditioner ``z = D^-1/2 G D^-1/2 r`` (muGrid's ``GreenJacobiPreconditioner``).

    Parameters
    ----------
    discretization : muFFTTO.discretization.Discretization
    reference_material : ndarray
        Reference of the Green operator, usually ``2 mu I_sym`` (:func:`isotropic_identity`) or the identity
        (conductivity): the Jacobi diagonal carries the local magnitude.
    material : muGrid field or ScaledMaterial
        Material of the system matrix (for its diagonal ``D``).
    formulation, name
        As for :class:`Green`.
    """

    def __init__(self, discretization, reference_material, material, formulation=None, name='green-jacobi'):
        self.discretization = discretization
        self.formulation = formulation
        self.name = name
        self.green = Green(discretization, reference_material, formulation=formulation, name=f'{name}-green')
        self._mugrid = mugrid_preconditioners.GreenJacobiPreconditioner(
            self.green, self._diagonal(material), name=name, communicator=discretization.communicator)

    def _diagonal(self, material):
        return jacobi_diagonal(self.discretization, material, self.formulation, name=f'{self.name}-diagonal')

    def update(self, material):
        """Recompute the Jacobi diagonal for a new material (the Green part does not change)."""
        self._mugrid.update_diagonal(self._diagonal(material))

    def apply(self, r, z):
        self._mugrid.apply(r, z)


class Dual(mugrid_preconditioners.Preconditioner):
    """
    Dual preconditioner ``z = G K_dual G r`` with ``K_dual = B^T W (C_ref C^-1 C_ref) B``.

    ``G`` is the Green preconditioner of ``C_ref``, the stiff (solid) tangent. For ``C = s(x) C_ref`` (a
    :class:`muFFTTO.material_data.ScaledMaterial`) the dual material is ``C_ref / s(x)``; it is evaluated from the scale of
    ``C`` at every application, so it follows the material without an update. ``C`` must be invertible everywhere
    (no true void: use a small residual stiffness).

    Adapted grids: ``K_dual`` is the stiffness of the regular grid with the dual of the pulled-back tangent (see the
    module docstring and :func:`dual_material`); for ``C = s(x) C_ref`` it is ``D_1 / s(x)`` with ``D_1`` the dual
    material of ``C_ref`` on the grid, divided by the current scale at every application. Call :meth:`update` after
    moving the grid.

    Parameters
    ----------
    discretization : muFFTTO.discretization.Discretization
    reference_material : ndarray
        ``C_ref``.
    material : muGrid field or ScaledMaterial
        The tangent ``C(x)`` of the system matrix.
    formulation : str, optional
        As for :class:`Green`.
    green : Green, optional
        A Green preconditioner of ``C_ref`` to share; default: a new one.
    name : str
        Prefix of the work fields.
    """

    def __init__(self, discretization, reference_material, material, formulation=None, green=None, name='dual'):
        self.discretization = discretization
        self.reference_material = np.asarray(reference_material)
        self.formulation = formulation
        self.name = name
        self.green = green if green is not None else Green(discretization, reference_material,
                                                           formulation=formulation, name=f'{name}-green')
        self._work = [discretization.get_unknown_size_field(name=f'{name}-work-{i}') for i in range(2)]
        self.dual_material = None
        self._unit_dual = self._scale = None        # adapted grid, C = s C_ref: D_1 and the scale s
        self.update(material)

    def update(self, material):
        """Recompute the dual material ``C_ref C^-1 C_ref`` (a ScaledMaterial needs no update, apart from a new
        grid)."""
        d = self.discretization
        if d.grid.is_adapted and isinstance(material, ScaledMaterial):
            self._scale = _reference_scale(material, self.reference_material)
            self._unit_dual = dual_material(d, self.reference_material,
                                            ScaledMaterial([(1.0, self.reference_material)]),
                                            out=self._unit_dual, name=f'{self.name}-unit-material')
            if self.dual_material is None or isinstance(self.dual_material, ScaledMaterial):
                self.dual_material = d.get_material_data_size_field_mugrid(name=f'{self.name}-material')
            return
        self._unit_dual = self._scale = None
        out = None if isinstance(self.dual_material, ScaledMaterial) else self.dual_material
        self.dual_material = dual_material(d, self.reference_material, material, out=out,
                                           name=f'{self.name}-material')

    def apply(self, r, z):
        d = self.discretization
        work_1, work_2 = self._work
        self.green.apply(r, work_1)
        if self._scale is not None:                 # adapted grid, C = s C_ref: D_1 / s of the current scale
            self.dual_material.s[...] = self._unit_dual.s / ScaledMaterial._scale_array(self._scale)
        with d.regular_grid():                      # on an adapted grid the dual of C~ is a tangent of the regular grid
            d.apply_system_matrix_mugrid(material_data_field=self.dual_material, input_field_inxyz=work_1,
                                         output_field_inxyz=work_2, formulation=self.formulation)
        self.green.apply(work_2, z)


class CorrectedGreen(mugrid_preconditioners.Preconditioner):
    """
    Green preconditioner of the constrained reference problem, ``z = (Q K_ref Q)^-1 r`` on the free dofs.

    With prescribed dofs (projection ``P``, ``Q = I - P``) CG solves ``Q K Q u = Q b``. The projected Green
    ``Q G Q`` (:class:`Green` and :meth:`muFFTTO.constraints.NodalConstraints.project_preconditioner`) is not the
    inverse of the constrained reference problem: its largest eigenvalue grows like ``1/h`` for a clamped face, and so
    does the number of CG iterations. This preconditioner is that inverse (the capacitance-matrix method of fast
    Poisson solvers, Buzbee et al. 1971, used as a preconditioner): for ``C <= C_ref`` everywhere (void included) the
    eigenvalues of the preconditioned system are at most 1, for any set of prescribed dofs and pixel size, and the
    number of iterations does not grow under refinement. The system and its solution do not change.

    Applying it means solving the saddle-point problem ``K_ref z + P lambda = r``, ``P z = 0`` with the Green
    operator ``G`` (``K_ref`` is singular on the ``nb`` translations ``N``, which ``G`` omits): ``z = G (r - lambda) -
    N mu`` with the reaction ``lambda`` at the fixed dofs and ``mu`` from the small bordered system

        [S    P N] [lambda]   [P G r]
        [N^T P  0] [ mu   ] = [N^T r],     S = P G P   (the capacitance matrix, m x m, symmetric positive definite)

    of the ``m`` fixed dofs. One application costs two Green applications and one solve with ``S``:

    * ``'planes'``: the fixed dofs are full grid planes (the clamped faces of a :class:`muFFTTO.domain.Domain`,
      :meth:`muFFTTO.discretization.Discretization.boundary_constraints`). Parallel planes: ``S`` is block-circulant along
      them and is inverted exactly by an FFT over the planes (setup: one Green application per plane and component).
      Planes of several directions (the faces of a box): inner PCG, each family of parallel planes inverted by its
      FFT (block Jacobi; dofs at the crossings belong to every family that contains them). Further fixed dofs
      that are not on full planes (e.g. the nodes in contact with an obstacle, on top of a clamped face): a Schur
      complement, ``S_ee - S_ep S_pp^-1 S_pe``, assembled (one Green application and one plane solve per further
      dof) and factorized; the plane block keeps its FFT solve.
    * ``'dense'``: ``S`` assembled (one Green application per fixed dof) and factorized; for few fixed dofs.
    * ``'cg'``: inner CG with ``S`` applied by one Green application per step, for any fixed set.
    * ``'auto'`` (default): ``'planes'`` if the fixed dofs contain full planes and at most 1000 further dofs, else
      ``'dense'`` up to 1000 fixed dofs, else ``'cg'``.

    An inner iteration must be accurate (relative residual ``tol``; a loose inner solve makes the preconditioner
    change between outer iterations, and the outer CG breaks down).

    Parameters
    ----------
    discretization : muFFTTO.discretization.Discretization
    reference_material : ndarray
        Homogeneous reference tangent (as for :class:`Green`); ``C <= C_ref`` gives eigenvalues at most 1.
    constraints : muFFTTO.constraints.NodalConstraints
        The prescribed dofs, those of the outer CG (prescribed values do not matter: they enter the right-hand side).
    formulation : str, optional
        ``'small_strain'`` for elasticity, as for the system matrix.
    solver : str, optional
        ``'auto'``, ``'planes'``, ``'dense'`` or ``'cg'`` (see above).
    tol : float, optional
        Relative residual of the inner iterations (default: 1e-8 for ``'cg'``, 1e-6 for the inner PCG of planes in
        several directions).
    name : str, optional
        Prefix of the work fields.

    Attributes
    ----------
    nb_fixed : int
        ``m``, the number of fixed dofs.
    nb_extra : int
        ``'planes'``: the fixed dofs that are not on full planes (handled by the Schur complement).
    solver : str
        The solve of ``S`` that is used (``'planes'``, ``'dense'`` or ``'cg'``).
    inner_iterations : list of int
        The iterations of the inner (P)CG in every application (empty for an exact solve of ``S``).

    Notes
    -----
    The fixed dofs are gathered on every MPI rank (a vector of length ``m``, the nodes on the clamped faces), so the
    small algebra (FFT over the planes, dense factorization, inner CG) is the same on every rank, while the Green
    applications stay distributed. On the GPU the Green applications run on the device and the vectors of length
    ``m`` on the host.
    """

    DENSE_LIMIT = 1000

    def __init__(self, discretization, reference_material, constraints, formulation=None, solver='auto', tol=None,
                 name='corrected-green'):
        disc = discretization
        self.discretization = disc
        self.constraints = constraints
        self.green = Green(disc, reference_material, formulation=formulation, name=name + '-green')
        self.inner_iterations = []
        self._fields = {key: disc.get_unknown_size_field(name=f'{name}-{key}') for key in ('E', 'GE', 'Gr', 'w')}
        self._comm = disc.communicator.mpi4py_comm if disc.communicator.size > 1 else None
        self.nb_components = int(disc.unknown_size[0])
        self._setup_global_numbering()
        if self.nb_fixed == 0:
            raise ValueError('CorrectedGreen needs prescribed dofs (else use Green)')

        # the translations at the fixed dofs, B = P N [m, nb]
        self._B = np.stack([(self.dofs[0] == c).astype(float) for c in range(self.nb_components)], axis=1)
        families, on_planes = self._plane_families() if solver in ('auto', 'planes') else ([], None)
        if solver == 'planes' and not families:
            raise ValueError("solver='planes': the fixed dofs contain no full grid planes")
        extra = np.flatnonzero(~on_planes) if families else np.zeros(0, dtype=np.intp)
        if solver == 'auto':
            if families and len(extra) <= self.DENSE_LIMIT:
                solver = 'planes'
            else:
                solver = 'dense' if self.nb_fixed <= self.DENSE_LIMIT else 'cg'
        if solver not in ('planes', 'dense', 'cg'):
            raise ValueError(f"Unknown solver {solver!r}; choose from 'auto', 'planes', 'dense', 'cg'")
        self.solver = solver
        self.tol = tol if tol is not None else (1e-8 if solver == 'cg' else 1e-6)
        self.nb_extra = len(extra) if solver == 'planes' else 0
        if solver == 'planes':
            self._families = [self._family_symbol(axis, rows) for axis, rows in families]
            self._on_planes = on_planes.astype(float)                  # 1 on the dofs of the planes, 0 on the others
            self._extra = extra if len(extra) else None
            if self._extra is not None:
                self._setup_schur_complement()
        elif solver == 'dense':
            self._factor = self._assemble_and_factorize()
        # elimination of the translations: W = S^-1 B, mu = (B^T W)^-1 (B^T S^-1 g - N^T r)
        self._W = np.stack([self._solve_S(self._B[:, c], tol=min(self.tol, 1e-10))
                            for c in range(self.nb_components)], axis=1)
        self._BW_inv = np.linalg.inv(self._B.T @ self._W)
        self.inner_iterations = []

    # ---------------------------------------------------------------- the fixed dofs, on every rank
    def _setup_global_numbering(self):
        """``self.dofs [2 + d, m]``: the global indices (component, node, pixel) of all fixed dofs, sorted; the
        positions of this rank's dofs in that order (for gather / scatter). The local dofs and their indices into
        ``field.s`` are those of the constraints (``_dofs_local``, ``_indices``), in the same order."""
        disc = self.discretization
        local = np.asarray(self.constraints._dofs_local).reshape(-1, 2 + disc.domain_dimension).copy()
        local[:, 2:] += np.asarray(disc.fft.subdomain_locations)
        self._global_shape = (int(disc.unknown_size[0]), disc.nb_nodes_per_pixel) + tuple(disc.nb_of_pixels_global)
        flat_local = np.ravel_multi_index(tuple(local.T), self._global_shape) if len(local) else np.zeros(0, int)
        flat_all = np.concatenate(self._comm.allgather(flat_local)) if self._comm is not None else flat_local
        sizes = self._comm.allgather(len(flat_local)) if self._comm is not None else [len(flat_local)]
        order = np.argsort(flat_all, kind='stable')
        self._position = np.empty_like(order)
        self._position[order] = np.arange(len(order))          # place of every gathered entry in the sorted order
        rank = self._comm.rank if self._comm is not None else 0
        start = int(np.sum(sizes[:rank]))
        self._my_positions = self._position[start:start + len(flat_local)]
        self.nb_fixed = len(flat_all)
        self.dofs = np.stack(np.unravel_index(flat_all[order], self._global_shape)) if self.nb_fixed else None

    def _gather(self, field):
        """The values of ``field`` at the fixed dofs, a host vector of length m in the global order."""
        local = np.asarray(tensor_operations.to_host(field.s[self.constraints._indices]), dtype=float)
        values = np.concatenate(self._comm.allgather(local)) if self._comm is not None else local
        out = np.empty(self.nb_fixed)
        out[self._position] = values
        return out

    def _scatter(self, values, field):
        """``field = E values``: zero, with ``values`` (global order) at the fixed dofs of this rank."""
        field.s[...] = 0.0
        if len(self._my_positions):
            xp = tensor_operations.get_array_module(field.s)
            field.s[self.constraints._indices] = xp.asarray(values[self._my_positions])

    def _apply_S(self, y):
        """``S y = P G P y``: one Green application."""
        self._scatter(y, self._fields['E'])
        self.green.apply(self._fields['E'], self._fields['GE'])
        return self._gather(self._fields['GE'])

    # ---------------------------------------------------------------- full grid planes
    def _plane_families(self):
        """The full grid planes among the fixed dofs: ``[(axis, rows)]``, one entry per normal axis with ``rows``
        the (plane index, component) of its planes, and the boolean mask of the fixed dofs that lie on them."""
        disc = self.discretization
        if disc.nb_nodes_per_pixel != 1:
            return [], None
        grid = np.asarray(disc.nb_of_pixels_global)
        component, pixel = self.dofs[0], self.dofs[2:]
        covered = np.zeros(self.nb_fixed, dtype=bool)
        families = []
        for axis in range(disc.domain_dimension):
            plane_size = int(np.prod(np.delete(grid, axis)))
            rows = []
            for c in range(self.nb_components):
                planes, counts = np.unique(pixel[axis][component == c], return_counts=True)
                for p in planes[counts == plane_size]:
                    rows.append((int(p), c))
                    covered |= (component == c) & (pixel[axis] == p)
            if rows:
                families.append((axis, rows))
        return families, covered

    def _family_symbol(self, axis, rows):
        """The FFT inverse of ``S`` restricted to one family of parallel planes (normal ``axis``, ``rows`` (plane,
        component)): the response of ``S`` to a unit force at the node 0 of every row, its FFT over the plane, a
        ``rows x rows`` block per wave number, inverted."""
        disc = self.discretization
        in_plane = [a for a in range(disc.domain_dimension) if a != axis]
        shape = tuple(disc.nb_of_pixels_global[a] for a in in_plane)
        flat_sorted = np.ravel_multi_index(tuple(self.dofs), self._global_shape)
        index = np.empty((len(rows),) + shape, dtype=np.intp)
        grids = np.meshgrid(*[np.arange(n) for n in shape], indexing='ij')
        for k, (plane, component) in enumerate(rows):
            pixel = [None] * disc.domain_dimension
            pixel[axis] = np.full(shape, plane)
            for a, g in zip(in_plane, grids):
                pixel[a] = g
            flat = np.ravel_multi_index((np.full(shape, component), np.zeros(shape, int), *pixel), self._global_shape)
            index[k] = np.searchsorted(flat_sorted, flat)
        kernel = np.empty((len(rows), len(rows)) + shape)
        unit = np.zeros(self.nb_fixed)
        for l in range(len(rows)):
            unit[index[(l,) + (0,) * len(shape)]] = 1.0
            kernel[:, l] = self._apply_S(unit)[index]
            unit[:] = 0.0
        axes = tuple(range(2, 2 + len(shape)))
        symbol = np.moveaxis(np.fft.fftn(kernel, axes=axes), (0, 1), (-2, -1))       # [w..., k, l]
        symbol = 0.5 * (symbol + np.conj(np.swapaxes(symbol, -1, -2)))
        return index, np.linalg.inv(symbol)

    def _apply_family(self, index, symbol_inv, g):
        """``S_family^-1 g`` on the dofs of one family (an array over its rows and in-plane nodes)."""
        axes = tuple(range(1, index.ndim))
        g_hat = np.moveaxis(np.fft.fftn(g[index], axes=axes), 0, -1)                    # [w..., l]
        return np.real(np.fft.ifftn(np.moveaxis(np.einsum('...kl,...l->...k', symbol_inv, g_hat), -1, 0), axes=axes))

    def _apply_families(self, g):
        """One family: the exact ``S^-1 g``; several: the block-Jacobi sum over the families (overlapping)."""
        out = np.zeros_like(g)
        for index, symbol_inv in self._families:
            np.add.at(out, index, self._apply_family(index, symbol_inv, g))
        return out

    # ---------------------------------------------------------------- solves with S
    def _assemble_and_factorize(self):
        import scipy.linalg
        S = np.empty((self.nb_fixed, self.nb_fixed))
        unit = np.zeros(self.nb_fixed)
        for j in range(self.nb_fixed):
            unit[j] = 1.0
            S[:, j] = self._apply_S(unit)
            unit[j] = 0.0
        return scipy.linalg.cho_factor(0.5 * (S + S.T))

    def _setup_schur_complement(self):
        """The fixed dofs off the planes (``e``): the columns ``S e_j`` (one Green application each), ``Y =
        S_pp^-1 S_pe`` (one plane solve each) and the factorized Schur complement ``S_ee - S_ep Y``."""
        import scipy.linalg
        unit = np.zeros(self.nb_fixed)
        self._S_extra = np.empty((self.nb_fixed, len(self._extra)))
        for j, position in enumerate(self._extra):
            unit[position] = 1.0
            self._S_extra[:, j] = self._apply_S(unit)
            unit[position] = 0.0
        self._Y = np.stack([self._solve_planes(self._S_extra[:, j] * self._on_planes, tol=min(self.tol, 1e-10))
                            for j in range(len(self._extra))], axis=1)
        planes = self._on_planes > 0
        schur = self._S_extra[self._extra] - self._S_extra[planes].T @ self._Y[planes]
        self._schur = scipy.linalg.cho_factor(0.5 * (schur + schur.T))

    def _solve_planes(self, g, tol=None):
        """``S_pp^-1 g_p`` on the dofs of the planes (zero on the others): exact for one family of parallel planes,
        else an inner PCG preconditioned by the plane FFTs."""
        if len(self._families) == 1:
            return self._apply_families(g)

        def apply_S_planes(y):
            return self._on_planes * self._apply_S(self._on_planes * y)

        return self._pcg(apply_S_planes, self._apply_families, self._on_planes * g, tol)

    def _solve_S(self, g, tol=None):
        """``S^-1 g``: exact (one family of planes, dense), by block elimination (planes and further dofs) or by an
        inner (P)CG to the relative residual ``tol``."""
        if self.solver == 'dense':
            import scipy.linalg
            return scipy.linalg.cho_solve(self._factor, g)
        if self.solver == 'planes':
            if self._extra is None:
                return self._solve_planes(g, tol)
            import scipy.linalg
            w = self._solve_planes(g, tol)                                         # S_pp^-1 g_p
            planes = self._on_planes > 0
            reaction_extra = scipy.linalg.cho_solve(self._schur, g[self._extra] - self._S_extra[planes].T @ w[planes])
            out = w - self._Y @ reaction_extra                                     # S_pp^-1 (g_p - S_pe lambda_e)
            out[self._extra] = reaction_extra
            return out
        return self._pcg(self._apply_S, lambda residual: residual, g, tol)

    def _pcg(self, apply, precondition, g, tol=None):
        """An inner PCG for ``apply(x) = g`` to the relative residual ``tol``."""
        tol = self.tol if tol is None else tol
        x, residual = np.zeros_like(g), g.copy()
        z = precondition(residual)
        direction, rz, target = z.copy(), residual @ z, tol * np.linalg.norm(g)
        iterations = 0
        while np.linalg.norm(residual) > target:
            if iterations == 10 * self.nb_fixed + 100:
                raise RuntimeError(f'CorrectedGreen: the inner CG did not converge (tol {tol:g})')
            image = apply(direction)
            alpha = rz / (direction @ image)
            x += alpha * direction
            residual -= alpha * image
            z = precondition(residual)
            rz, rz_old = residual @ z, rz
            direction = z + (rz / rz_old) * direction
            iterations += 1
        self.inner_iterations.append(iterations)
        return x

    # ---------------------------------------------------------------- application
    def apply(self, r, z):
        disc = self.discretization
        Gr, w = self._fields['Gr'], self._fields['w']
        self.green.apply(r, Gr)                                              # G r
        x = self._solve_S(self._gather(Gr))                                  # S^-1 P G r
        N_r = np.array([float(disc.mpi_reduction.sum(np.asarray(float(r.s[c].sum()))))
                        for c in range(self.nb_components)])                 # N^T r
        mu = self._BW_inv @ (self._B.T @ x - N_r)
        reaction = x - self._W @ mu                                          # lambda
        self._scatter(reaction, w)
        w.s[...] = r.s - w.s                                                 # r - lambda
        self.green.apply(w, z)                                               # G (r - lambda)
        for c in range(self.nb_components):
            z.s[c] -= mu[c]                                                  # - N mu
        self.constraints.apply_free_node_projection(z)                       # P z = 0 (round-off)
        disc.fft.communicate_ghosts(z)


def isotropic_identity(dim):
    """``I_sym``: the symmetric fourth-order identity, ``2 mu I_sym`` is the Green-Jacobi reference of elasticity."""
    identity = np.eye(dim)
    return 0.5 * (np.einsum('ik,jl->ijkl', identity, identity) + np.einsum('il,jk->ijkl', identity, identity))


def _mandel_pairs(dim):
    return [(0, 0), (1, 1), (0, 1)] if dim == 2 else [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]


def to_mandel(C):
    """Elasticity tensor ``C_ijkl[...]`` (minor symmetric) -> Mandel matrix ``M_ab[...]`` (3x3 in 2D, 6x6 in 3D);
    the inverse of ``M`` is the Mandel matrix of the inverse of ``C`` on symmetric tensors."""
    xp = tensor_operations.get_array_module(C)
    pairs = _mandel_pairs(C.shape[0])
    weight = [1.0 if i == j else np.sqrt(2.0) for i, j in pairs]
    return xp.stack([xp.stack([weight[a] * weight[b] * C[i, j, k, l] for b, (k, l) in enumerate(pairs)])
                     for a, (i, j) in enumerate(pairs)])


def from_mandel(M, dim):
    """Inverse of :func:`to_mandel`."""
    xp = tensor_operations.get_array_module(M)
    pairs = _mandel_pairs(dim)
    weight = [1.0 if i == j else np.sqrt(2.0) for i, j in pairs]
    C = xp.zeros((dim, dim, dim, dim) + M.shape[2:], dtype=M.dtype)
    for a, (i, j) in enumerate(pairs):
        for b, (k, l) in enumerate(pairs):
            for ii, jj in {(i, j), (j, i)}:
                for kk, ll in {(k, l), (l, k)}:
                    C[ii, jj, kk, ll] = M[a, b] / (weight[a] * weight[b])
    return C


def _reference_scale(material, reference_material):
    """the scale s of a ScaledMaterial s(x) C_ref (one term with the reference tensor)"""
    if len(material.terms) != 1 or not np.allclose(tensor_operations.to_host(material.terms[0][1]),
                                                   reference_material):
        raise ValueError('dual_material: a ScaledMaterial must be s(x) C_ref (one term with the reference)')
    return material.terms[0][0]


def _pointwise_inverse(C, elasticity, xp):
    """``C^-1`` at every point of the material array ``C`` (``[d, d(, d, d), ...]``): conductivity ``A^-1``,
    elasticity the inverse on the symmetric strains (Mandel)."""
    if not elasticity:                                       # conductivity: A_ij[...]
        return xp.moveaxis(xp.linalg.inv(xp.moveaxis(C, (0, 1), (-2, -1))), (-2, -1), (0, 1))
    M = xp.moveaxis(to_mandel(C), (0, 1), (-2, -1))
    return from_mandel(xp.moveaxis(xp.linalg.inv(M), (-2, -1), (0, 1)), C.shape[0])


def dual_material(discretization, reference_material, material, out=None, name='dual-material'):
    """
    The dual material ``C_ref C(x)^-1 C_ref``.

    * ``material`` a :class:`muFFTTO.material_data.ScaledMaterial` with one term ``s(x) C_ref``: ``C_ref / s(x)`` as a
      ScaledMaterial evaluated from ``s`` at every application (nothing stored).
    * conductivity field ``A_ij``: ``A_ref A^-1 A_ref`` pointwise.
    * elasticity field ``C_ijkl``: pointwise on the symmetric strains (Mandel), 2D and 3D.

    Adapted grid (``discretization.grid.is_adapted``): the dual of the pulled-back tangent ``C~ = J F^-1 C F^-T``,

        ``C_ref S~ C_ref``  with the pulled-back compliance  ``S~ = F^T C^-1 F / J``

    (:meth:`muFFTTO.grids.AdaptedGrid.pull_back_compliance`, ``C^-1`` as above), a full field of the current
    material (also for a ScaledMaterial). It is a tangent of the regular grid: apply it inside
    ``discretization.regular_grid()``, as :class:`Dual` does. For ``F = I`` it is the dual material above.

    ``out``: the field to write a full-field result into (default: a new field ``name``).
    """
    adapted = discretization.grid.is_adapted
    if isinstance(material, ScaledMaterial):
        scale = _reference_scale(material, reference_material)
        if not adapted:
            return ScaledMaterial([(lambda: 1.0 / ScaledMaterial._scale_array(scale), reference_material)])
    if out is None:
        out = discretization.get_material_data_size_field_mugrid(name=name)
    xp = tensor_operations.get_array_module(out.s)
    reference = xp.asarray(reference_material)
    if not adapted:
        C = material.s
        if reference.ndim == 2:                              # conductivity: A_ij[q, x, y(, z)]
            A = xp.moveaxis(C, (0, 1), (-2, -1))
            out.s[...] = xp.moveaxis(reference @ xp.linalg.inv(A) @ reference, (-2, -1), (0, 1))
            return out
        M_ref = to_mandel(reference)
        M = xp.moveaxis(to_mandel(C), (0, 1), (-2, -1))
        out.s[...] = from_mandel(xp.moveaxis(M_ref @ xp.linalg.inv(M) @ M_ref, (-2, -1), (0, 1)), reference.shape[0])
        return out

    # adapted grid: the compliance C^-1 (written into out), pulled back, between two C_ref
    if isinstance(material, ScaledMaterial):                 # C = s C_ref: C^-1 = C_ref^-1 / s
        spatial = (np.newaxis,) * (out.s.ndim - reference.ndim)
        out.s[...] = _pointwise_inverse(reference, reference.ndim == 4, xp)[(Ellipsis,) + spatial]
        out.s[...] /= xp.asarray(ScaledMaterial._scale_array(scale))
    else:
        out.s[...] = _pointwise_inverse(material.s, reference.ndim == 4, xp)
    S = discretization.grid.pull_back_compliance(out, name=f'{name}-pulled-back-compliance').s
    if reference.ndim == 2:
        out.s[...] = xp.einsum('ia,abq...,bj->ijq...', reference, S, reference)
    else:
        out.s[...] = xp.einsum('ijab,abcdq...,cdkl->ijklq...', reference, S, reference)
    return out
