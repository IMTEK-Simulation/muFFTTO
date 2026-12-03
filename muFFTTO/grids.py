"""
Grids: where the nodes of a discretization are in physical space.

muFFTTO computes on a regular grid of pixels (voxels in 3D): the unknowns, the FFT and the preconditioners live
there. A grid maps this regular grid, with reference coordinates ``X``, onto the physical grid

    x = phi(X) = X + d(X),

with ``d`` the periodic displacement of the grid nodes. Every pixel stays one element with the same neighbours,
only its nodes move.

The two grids
-------------
``Discretization(..., grid='regular')`` (the default) has the regular grid ``x = X`` (:class:`RegularGrid`):
nothing is stored or computed.

``Discretization(..., grid='adapted')`` has a grid whose nodes can be moved (:class:`AdaptedGrid`). It starts as
the regular grid; ``discretization.grid.set_grid_deformation(x)`` moves its vertices to ``x`` and can be called
again at any time (another geometry, another adaptation method, a grid that follows an evolving interface).
Where the vertices go is decided outside, by any algorithm that gives their coordinates, e.g. an interface-fitted
grid of :mod:`muFFTTO.grid_adaptation`::

    disc = domain.Discretization(cell, nb_of_pixels_global=(64, 64), element_type='bilinear_rectangle',
                                 grid='adapted')
    x, phase = grid_adaptation.zecevic(disc, geometry='circle_inclusion')     # the adaptation method
    disc.grid.set_grid_deformation(x, phase=phase)
    phase = disc.grid.phase              # the phase of every local pixel, consistent with the fitted grid

or an analytic map (here on the unit cell)::

    X = disc.grid.regular_vertex_coordinates()                       # [dim, Nx, Ny]
    disc.grid.set_grid_deformation(X + 0.02 * np.sin(2 * np.pi * X[::-1]))

Pull-back to the regular grid
-----------------------------
At every quadrature point, with ``F = dx/dX = I + grad_X d`` and ``J = det F``,

    grad_x v = grad_X v . F^-1        (chain rule)
    dx       = J dX                   (volume change)

so the operators of the physical grid are those of the regular grid (gradient ``B``, quadrature weights ``W``) with
three changes:

    physical gradient             B_x u            = (B u) . F^-1
    physical quadrature weights   W_x              = W J
    weak divergence               B_x^T W_x sigma  = B^T W [J sigma . F^-T]

and the system matrix is ``K u = B_x^T W_x C B_x u``. :class:`muFFTTO.domain.Discretization` applies these changes
in its gradient operator, its transposed gradient operator and its quadrature weights. The system matrix, the
right-hand side, stresses, energies and everything built from them therefore work on every grid, for small and
finite strain (the first Piola-Kirchhoff stress is pulled back like any flux); the material models never see the
grid. The Green preconditioner keeps the operator of the regular grid (it must be the same in
every pixel); the Jacobi diagonal is that of the physical ``K``.

Conventions
-----------
* The vertices (pixel corners) are moved; the map is multilinear inside a pixel. Elements with more nodes per pixel
  (biquadratic) place their further nodes on this map (subparametric elements).
* The macroscopic gradient ``E`` is physical: ``u = E . x + u~`` with a periodic fluctuation ``u~``.
* The material data stay one value per pixel (or per quadrature point), as on the regular grid.
* A grid is valid if ``J > 0`` at every quadrature point of every element; :meth:`AdaptedGrid.set_grid_deformation`
  checks it.
"""
import itertools

import numpy as np

from . import tensor_operations
from .material_data import ScaledMaterial
from .tensor_operations import quad_point_blocks


class RegularGrid:
    """The regular grid ``x = X`` (``grid='regular'``, the default): the operators of the regular grid are used as
    they are."""

    is_adapted = False
    phase = None

    def set_grid_deformation(self, coordinates, phase=None):
        raise ValueError("this discretization has the regular grid: create it with grid='adapted' to move its nodes")

    def __repr__(self):
        return 'RegularGrid()'


class AdaptedGrid:
    """The grid of a discretization with ``grid='adapted'``: its vertices are moved with
    :meth:`set_grid_deformation`. It starts as the regular grid (``x = X``, ``F = I``, ``J = 1``).

    It holds, for the local subdomain of the discretization:

    ===================  ==================================================================================
    ``displacement``     nodal field ``[dim, n, x, y(, z)]``: the grid displacement d, ``x = X + d``
    ``F_inv``            quadrature field ``[dim, dim, q, x, y(, z)]``: ``F^-1``
    ``J``                quadrature field ``[q, x, y(, z)]``: ``J = det F``
    ``phase``            ``[x, y(, z)]``: the phase of every local pixel, if one was given (else None)
    ``min_J, max_J``     smallest and largest J of the whole grid (all MPI ranks)
    ===================  ==================================================================================
    """

    is_adapted = True

    def __init__(self, discretization):
        disc = discretization
        dim = disc.domain_dimension
        if disc.discretization_type != 'finite_element':
            raise NotImplementedError("grid='adapted' needs discretization_type='finite_element'")
        if dim not in (2, 3):
            raise NotImplementedError("grid='adapted' needs a 2D or 3D discretization")
        if disc.nb_nodes_per_pixel not in (1, 4) or (disc.nb_nodes_per_pixel == 4 and dim != 2):
            raise NotImplementedError(f"grid='adapted': element {disc.element_type!r} is not supported")
        if disc.hourglass_control is not None:
            raise NotImplementedError("grid='adapted': hourglass control (trilinear_hexahedron_1Q_hg) is not "
                                      "implemented")
        self.discretization = disc
        self._work_fields = {}
        self._pixel_index = np.asarray(tensor_operations.to_host(disc.fft.icoords))   # [dim, x, y(, z)], global
        self._node_position = self._node_positions_in_pixel(disc)                     # [dim, n], in pixel units

        self.displacement = disc.get_custom_size_nodal_field('grid_displacement', (dim,))
        self.F_inv = disc.get_custom_size_quad_field('grid_F_inv', (dim, dim))
        self.J = disc.field_collection.real_field(name='grid_J', components=(), sub_pt='quad_points')

        # the regular grid: d = 0, F^-1 = I, J = 1
        xp = tensor_operations.get_array_module(self.J.s)
        self.displacement.s[...] = 0.0
        self.F_inv.s[...] = xp.reshape(xp.eye(dim), (dim, dim) + (1,) * (self.F_inv.s.ndim - 2))
        self.J.s[...] = 1.0
        self.min_J = self.max_J = 1.0
        self.phase = None

    def regular_vertex_coordinates(self):
        """The vertices of the regular grid, ``X [dim, Nx, Ny(, Nz)]``: vertex ``(i, j(, k))``, the lower-left corner
        of pixel ``(i, j(, k))``, is at ``(i h_x, j h_y(, k h_z))``. The whole grid, in the layout that
        :meth:`set_grid_deformation` expects."""
        disc = self.discretization
        dim = disc.domain_dimension
        h = np.reshape(np.asarray(disc.pixel_size, dtype=float), (dim,) + (1,) * dim)
        return np.indices(disc.nb_of_pixels_global, dtype=float) * h

    def set_grid_deformation(self, coordinates, phase=None):
        """Move the vertices of the grid to ``coordinates`` and compute ``F^-1`` and ``J`` of the new grid.

        Parameters
        ----------
        coordinates : array ``[dim, Nx, Ny(, Nz)]``
            The physical coordinates ``x`` of the vertices: vertex ``(i, j(, k))`` is the lower-left corner of pixel
            ``(i, j(, k))``, at ``X`` of :meth:`regular_vertex_coordinates` on the regular grid. ``x - X`` must be
            periodic. The whole grid, the same on every MPI rank.
        phase : array ``[Nx, Ny(, Nz)]``, optional
            The phase of every pixel on the new grid (e.g. from the adaptation method). ``grid.phase`` is then the
            phase of the local pixels; without it ``grid.phase`` is None.

        Raises
        ------
        ValueError
            If the new grid is not valid (``J <= 0`` at a quadrature point) or an array has the wrong shape. The
            grid is then not changed.

        Notes
        -----
        The operators of the discretization use the new grid from their next call on. What was computed from the
        old grid has to be computed again: preconditioners that hold a diagonal of ``K`` (Jacobi, Green-Jacobi)
        and material fields filled from the old phase.
        """
        disc = self.discretization
        X = self.regular_vertex_coordinates()
        x = np.asarray(tensor_operations.to_host(coordinates), dtype=float)
        if x.shape != X.shape:
            raise ValueError(f'set_grid_deformation: coordinates of shape {x.shape}, the grid needs {X.shape} '
                             '([dim, Nx, Ny(, Nz)]: one vertex per pixel, its lower-left corner)')
        if phase is not None:
            phase = np.asarray(tensor_operations.to_host(phase))
            if phase.shape != X.shape[1:]:
                raise ValueError(f'set_grid_deformation: phase of shape {phase.shape}, the grid needs {X.shape[1:]}')

        old_displacement = self.displacement.s.copy()
        self._set_nodal_displacement(x - X)

        # F = I + grad_X d at the quadrature points, with the element's own gradient operator
        xp = tensor_operations.get_array_module(self.displacement.s)
        grad_d = self._work_field_like(self.F_inv)
        disc.fft.communicate_ghosts(self.displacement)
        disc.gradient_op.apply(nodal_field=self.displacement, quadrature_point_field=grad_d)
        F = xp.moveaxis(grad_d.s, (0, 1), (-2, -1)) + xp.eye(disc.domain_dimension)   # [q, x, y(, z), dim, dim]
        J = xp.linalg.det(F)

        # a valid grid has J > 0 at every quadrature point; otherwise keep the old grid
        local_min = float(J.min()) if J.size else np.inf
        local_max = float(J.max()) if J.size else -np.inf
        min_J = float(disc.mpi_reduction.min(np.asarray(local_min)))
        max_J = float(disc.mpi_reduction.max(np.asarray(local_max)))
        if not min_J > 0.0:
            self.displacement.s[...] = old_displacement
            where = ''
            if local_min <= 0.0:
                q, *pixel = np.unravel_index(int(xp.argmin(J)), J.shape)
                where = (f' (quadrature point {q} of pixel '
                         f'{tuple(int(i) for i in self._pixel_index[(slice(None), *pixel)])})')
            raise ValueError(f'set_grid_deformation: not a valid grid, det F = {min_J:.3g} <= 0{where}')

        self.F_inv.s[...] = xp.moveaxis(xp.linalg.inv(F), (-2, -1), (0, 1))
        self.J.s[...] = J
        self.min_J, self.max_J = min_J, max_J
        self.phase = None if phase is None else xp.asarray(phase[tuple(self._pixel_index)])

    # ------------------------------------------------------------------
    # the three changes of the operators (see the module docstring)
    # ------------------------------------------------------------------
    def apply_F_inv(self, gradient_field):
        """In place: ``G <- G . F^-1`` (``G_ij <- G_iJ F^-1_Jj``), the physical gradient ``grad_x = grad_X . F^-1``.

        ``gradient_field``: muGrid field ``[i, dim, q, x, y(, z)]`` (any number of rows ``i``)."""
        G, F_inv = gradient_field.s, self.F_inv.s
        xp = tensor_operations.get_array_module(G)
        for q in quad_point_blocks(G.shape[2], self.discretization.low_memory):
            G[:, :, q] = xp.einsum('iJq...,Jjq...->ijq...', G[:, :, q], F_inv[:, :, q])

    def apply_F_inv_transposed(self, flux_field):
        """``flux . F^-T`` (``s_iJ = flux_ij F^-1_Jj``), the transpose of :meth:`apply_F_inv`:
        ``(G . F^-1) : flux = G : (flux . F^-T)``. Written into a work field of this grid, which is returned; the
        input is not changed."""
        out = self._work_field_like(flux_field)
        flux, F_inv = flux_field.s, self.F_inv.s
        xp = tensor_operations.get_array_module(flux)
        for q in quad_point_blocks(flux.shape[2], self.discretization.low_memory):
            out.s[:, :, q] = xp.einsum('ijq...,Jjq...->iJq...', flux[:, :, q], F_inv[:, :, q])
        return out

    def multiply_by_J(self, quad_field):
        """``quad_field * J`` (the physical weights ``W_x = W J``) in a work field of this grid, which is returned;
        the input is not changed. ``quad_field``: any muGrid quadrature-point field ``[..., q, x, y(, z)]``."""
        out = self._work_field_like(quad_field)
        out.s[...] = quad_field.s * self.J.s
        return out

    def pull_back_tangent(self, material_data, name='pulled_back_tangent'):
        """The tangent of the regular grid that gives the same system matrix, ``K = B^T W C~ B``:

        elasticity    ``C~_iJkL = J F^-1_Jj C_ijkl F^-1_Ll``      (``[dim, dim, dim, dim, q, x, y(, z)]``)
        conductivity  ``A~_IJ   = J F^-1_Ii A_ij  F^-1_Jj``       (``[dim, dim, q, x, y(, z)]``)

        For tools that need the tangent itself (diagonal, multigrid, sparse assembly). ``C~`` has the major
        symmetry but not the minor ones. ``material_data``: a material-size muGrid field or a
        :class:`muFFTTO.material_data.ScaledMaterial` (``sum_k s_k C_k``, pulled back term by term). Returns a
        material-size field of the discretization."""
        disc = self.discretization
        out = disc.get_material_data_size_field_mugrid(name=name)
        xp = tensor_operations.get_array_module(out.s)
        F_inv, J = self.F_inv.s, self.J.s
        elasticity = out.s.ndim == F_inv.ndim + 2
        if not isinstance(material_data, ScaledMaterial):
            pattern = 'ijklq...,Jjq...,Llq...,q...->iJkLq...' if elasticity else 'ijq...,Iiq...,Jjq...,q...->IJq...'
            out.s[...] = xp.einsum(pattern, material_data.s, F_inv, F_inv, J)
            return out
        pattern = 'ijkl,Jjq...,Llq...,q...->iJkLq...' if elasticity else 'ij,Iiq...,Jjq...,q...->IJq...'
        out.s[...] = 0.0
        for scale, tensor in material_data.terms:          # constant tensor C_k, scale s_k: J s_k F^-1 C_k F^-T
            out.s[...] += xp.einsum(pattern, xp.asarray(tensor), F_inv, F_inv,
                                    J * xp.asarray(ScaledMaterial._scale_array(scale)))
        return out

    def pull_back_compliance(self, compliance, name='pulled_back_compliance'):
        """The compliance of the regular grid, the counterpart of :meth:`pull_back_tangent` for fluxes: with the
        flux of the regular grid ``tau = J sigma F^-T`` (``sigma = tau F^T / J``),

        elasticity    ``S~_iJkL = F_jJ S_ijkl F_lL / J``      (``sigma : S : sigma dx = tau : S~ : tau dX``)
        conductivity  ``S~_IJ   = F_iI S_ij  F_jJ / J``

        For an invertible tangent ``S = C^-1`` gives ``S~ = C~^-1``; the small-strain compliance (``C^-1`` on the
        symmetric strains) gives a generalised inverse of ``C~`` (``C~ S~ C~ = C~``). Used by the dual
        preconditioner. ``compliance``: a material-size muGrid field. Returns a material-size field of the
        discretization."""
        disc = self.discretization
        S = compliance.s
        out = disc.get_material_data_size_field_mugrid(name=name)
        xp = tensor_operations.get_array_module(S)
        F = xp.moveaxis(xp.linalg.inv(xp.moveaxis(self.F_inv.s, (0, 1), (-2, -1))), (-2, -1), (0, 1))
        J_inv = 1.0 / self.J.s
        if S.ndim == F.ndim + 2:                       # elasticity: [i, j, k, l, q, x, y(, z)]
            out.s[...] = xp.einsum('ijklq...,jJq...,lLq...,q...->iJkLq...', S, F, F, J_inv)
        else:                                          # conductivity: [i, j, q, x, y(, z)]
            out.s[...] = xp.einsum('ijq...,iIq...,jJq...,q...->IJq...', S, F, F, J_inv)
        return out

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _set_nodal_displacement(self, vertex_displacement):
        """The grid displacement at the nodes of the local pixels from the displacement of the vertices
        ``[dim, Nx, Ny(, Nz)]``: the vertex values, multilinear between the corners of the pixel for further nodes
        (the mid-side and centre nodes of the biquadratic element)."""
        disc = self.discretization
        dim = disc.domain_dimension
        nb_pixels = np.reshape(disc.nb_of_pixels_global, (dim,) + (1,) * dim)
        xp = tensor_operations.get_array_module(self.displacement.s)
        corner_displacement = {}
        for n in range(disc.nb_nodes_per_pixel):
            t = self._node_position[:, n]
            d_n = 0.0
            for corner in itertools.product((0, 1), repeat=dim):
                weight = np.prod([t[k] if corner[k] else 1.0 - t[k] for k in range(dim)])
                if weight == 0.0:
                    continue
                if corner not in corner_displacement:
                    index = (self._pixel_index + np.reshape(corner, (dim,) + (1,) * dim)) % nb_pixels
                    corner_displacement[corner] = vertex_displacement[(slice(None), *index)]
                d_n = d_n + weight * corner_displacement[corner]
            self.displacement.s[:, n] = xp.asarray(d_n)

    @staticmethod
    def _node_positions_in_pixel(discretization):
        """Positions of the nodes of a pixel relative to its corner node, in pixel units ``[dim, n]``."""
        dim = discretization.domain_dimension
        with discretization.regular_grid():
            coordinates = tensor_operations.to_host(discretization.get_nodal_points_coordinates().s)
        first_pixel = coordinates[(slice(None), slice(None)) + (0,) * dim]          # [dim, n]
        return (first_pixel - first_pixel[:, :1]) / np.asarray(discretization.pixel_size)[:, None]

    def _work_field_like(self, field):
        """A quadrature-point work field of this grid with the components of ``field`` (one per shape)."""
        shape = tuple(field.components_shape)
        if shape not in self._work_fields:
            self._work_fields[shape] = self.discretization.field_collection.real_field(
                name='grid_work_' + '_'.join(map(str, shape)), components=shape, sub_pt='quad_points')
        return self._work_fields[shape]

    def __repr__(self):
        return f'AdaptedGrid(J between {self.min_J:.3g} and {self.max_J:.3g})'
