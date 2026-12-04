"""
constraints.py
==============
Prescribed values on individual degrees of freedom (dofs) of a nodal field,
e.g. fixed or prescribed displacements of selected nodes, and the faces of a
body (:class:`muFFTTO.domain.Domain`): the clamps and the forces on its faces.

Notation (François)
-------------------
P     : projection onto the constrained dofs (keeps constrained, zeroes free)
Q=I-P : projection onto the free dofs (keeps free, zeroes constrained)

With prescribed values u_D on the constrained dofs, the linear system
K u = b is solved on the free dofs only,

    Q K Q u = Q b - Q K P(u_D),

and the full solution is u = Q(u) + P(u_D).

Faces of a body
---------------
A :class:`muFFTTO.domain.Domain` with faces that are not periodic is computed
on a periodic cell: the body plus a void frame. :func:`boundary_constraints`
fixes the nodes of every clamped (or sliding) face on the whole grid plane of
the face, the part in the void frame included. The void has zero stiffness,
so this does not change the problem, but the fixed set becomes a set of full
grid planes: the corrected Green preconditioner
(:class:`muFFTTO.preconditioners.CorrectedGreen`) then solves its capacitance
system by an FFT over the planes. :func:`boundary_forces` gives the consistent
nodal forces of tractions on the faces, integrated over the physical face
(on an adapted grid where its nodes are; :func:`face_nodes`). The faces are
given by node indices, so the constraints hold on every grid; a sliding face
must stay a plane normal to its axis.

Efficiency
----------
The constrained dofs are converted once to integer indices into the local
subdomain (``field.s``), on the device of the field (numpy / cupy). Q only
touches the constrained dofs, so its cost is O(nb constrained dofs), not
O(grid). On the GPU a single scatter kernel is used (CuPy fancy-index setitem
launches several kernels, ~10x slower).
"""

import itertools

import numpy as np

try:
    import cupy
except ImportError:  # CPU-only installation
    cupy = None

from muFFTTO.tensor_operations import to_host


class NodalConstraints:
    """
    Constrained dofs of a nodal (unknown-sized) field with prescribed values.

    Create from global dof indices (``NodalConstraints(...)``) or from a
    boolean mask on the local subdomain (``NodalConstraints.from_mask(...)``).

    Typical use with a linear solver::

        nodal_constraints = NodalConstraints(discretization, constrained_dofs_global, u_D)
        nodal_constraints.apply_to_rhs(rhs_field, K_fun)                 # Q b - Q K P(u_D)
        conjugate_gradients(hessp=nodal_constraints.project_operator(K_fun),        # Q K Q
                            prec=nodal_constraints.project_preconditioner(M_fun),   # Q M Q
                            b=rhs_field, x=solution_field, ...)
        nodal_constraints.impose_prescribed_values(solution_field)       # u = Q(u) + P(u_D)
    """

    def __init__(self, discretization, constrained_dofs_global, prescribed_values_global=0.0,
                 name='nodal_constraints'):
        """
        Parameters
        ----------
        discretization : muFFTTO.discretization.Discretization
        constrained_dofs_global : array_like of int, shape (nb_dofs, 2 + dim)
            One row per constrained dof: (component f, nodal point n, global pixel index x, y[, z]),
            i.e. a global index into a field of shape [f, n, x, y, z]. Every MPI rank passes all
            rows; each rank keeps the dofs of its own subdomain.
        prescribed_values_global : float or array_like, shape (nb_dofs,), optional
            Prescribed values u_D, in the order of ``constrained_dofs_global`` (default 0).
        name : str, optional
            Prefix of the fields allocated by this object (use distinct names for several objects).
        """
        dofs = np.atleast_2d(np.asarray(constrained_dofs_global, dtype=np.intp))
        # global pixel index -> local index of the subdomain of this rank
        dofs_local = dofs.copy()
        dofs_local[:, 2:] -= np.asarray(discretization.fft.subdomain_locations)
        self._is_owned = np.all((dofs_local[:, 2:] >= 0)
                                & (dofs_local[:, 2:] < np.asarray(discretization.fft.nb_subdomain_grid_pts)),
                                axis=1)
        self._nb_dofs_global_input = dofs.shape[0]
        self._setup(discretization, dofs_local[self._is_owned], name)
        self.set_prescribed_values(prescribed_values_global)

    @classmethod
    def from_mask(cls, discretization, constrained_mask, prescribed_values=0.0, name='nodal_constraints'):
        """
        Constrained dofs given by a boolean mask on the local subdomain.

        Parameters
        ----------
        discretization : muFFTTO.discretization.Discretization
        constrained_mask : muGrid field or array_like (numpy or cupy), broadcastable to [f, n, x, y, z]
            Nonzero (True) on constrained dofs of the local subdomain (``field.s`` layout), e.g. a
            displacement-sized field with 1 on constrained and 0 on free dofs. A mask of shape
            [x, y, z] constrains all components of all nodal points of the selected pixels.
            Read once here; the projections use the extracted indices, not the mask.
        prescribed_values : float, array_like or muGrid field, broadcastable to [f, n, x, y, z], optional
            Prescribed values u_D; only the entries at constrained dofs are used (default 0).
        name : str, optional
        """
        self = cls.__new__(cls)
        self._is_owned = None
        if hasattr(constrained_mask, 's'):  # muGrid field
            constrained_mask = constrained_mask.s
        shape = discretization.get_unknown_size_field(name=name + '_prescribed_values').s.shape
        mask = np.broadcast_to(to_host(constrained_mask).astype(bool), shape)
        self._setup(discretization, np.argwhere(mask), name)
        self.set_prescribed_values(prescribed_values)
        return self

    def _setup(self, discretization, dofs_local, name):
        self.discretization = discretization
        self.name = name
        self.device = discretization.device
        # P(u_D): prescribed values on constrained dofs, zero on free dofs
        self.prescribed_displacement_field = discretization.get_unknown_size_field(
            name=name + '_prescribed_values')
        self.prescribed_displacement_field.s[...] = 0
        self._K_u_D_field = discretization.get_unknown_size_field(name=name + '_K_prescribed_values')
        self._shape = self.prescribed_displacement_field.s.shape

        self.xp = cupy if self.device == 'gpu' else np
        self._dofs_local = dofs_local  # host copy [dof, (f, n, x, y)]
        self._dof_coordinates = None  # nodal coordinates of the constrained dofs, built on first use
        self.nb_local_constrained_dofs = dofs_local.shape[0]
        self.nb_constrained_dofs = int(discretization.mpi_reduction.sum(np.asarray(self.nb_local_constrained_dofs)))
        # one integer index array per axis of .s, on the device
        self._indices = tuple(self.xp.asarray(axis_indices) for axis_indices in dofs_local.T)
        if self.device == 'gpu':
            # raw indexing maps the logical flat index through the strides of the (ghosted) .s view
            self._flat_indices = cupy.asarray(np.ravel_multi_index(tuple(dofs_local.T), self._shape))
            self._zero_dofs_kernel = cupy.ElementwiseKernel('int64 dof', 'raw float64 x', 'x[dof] = 0',
                                                            'zero_constrained_dofs', no_return=True)

    # ------------------------------------------------------------------
    # prescribed values
    # ------------------------------------------------------------------
    def set_prescribed_values(self, prescribed_values):
        """
        Set new prescribed values u_D (e.g. in a load step); the constrained dofs stay the same.

        Parameters
        ----------
        prescribed_values : float, array_like or muGrid field
            Scalar, or values in the format of the constructor: shape (nb_dofs,) in the order of
            ``constrained_dofs_global`` for ``NodalConstraints(...)``, broadcastable to
            [f, n, x, y, z] for ``from_mask``.
        """
        self._store_prescribed_values(self._get_local_values(prescribed_values))

    def set_prescribed_total_displacement(self, total_displacement, macro_gradient_ij):
        """
        Prescribe the TOTAL displacement E.x + u_fluctuation on the constrained dofs, instead of the fluctuation.

        The unknown of the solver is the fluctuation, so u_D = u_total - E.x is stored. With
        total_displacement = 0 the constrained nodes do not move at all (the macroscopic deformation
        is cancelled there). The problem is then no longer a pure periodic homogenization problem.

        Parameters
        ----------
        total_displacement : float, array_like or muGrid field
            Total displacement on the constrained dofs, in the same format as ``set_prescribed_values``.
        macro_gradient_ij : array_like, shape (dim, dim)
            Macroscopic displacement gradient E; call again when E changes.
        """
        self._store_prescribed_values(self._get_local_values(total_displacement)
                                      - self._get_macro_displacement(macro_gradient_ij))

    def _get_local_values(self, prescribed_values):
        """Values at the local constrained dofs, on the device, from a scalar, array or field."""
        if hasattr(prescribed_values, 's'):  # muGrid field
            prescribed_values = prescribed_values.s
        if np.ndim(prescribed_values) == 0:
            return self.xp.full(self.nb_local_constrained_dofs, float(prescribed_values))
        if self._is_owned is not None:  # global dof list
            values = np.broadcast_to(to_host(prescribed_values).astype(float), (self._nb_dofs_global_input,))
            return self.xp.asarray(values[self._is_owned])
        # field-shaped values, gather at the constrained dofs
        values = self.xp.broadcast_to(self.xp.asarray(prescribed_values, dtype=float), self._shape)
        return values[self._indices]

    def _get_macro_displacement(self, macro_gradient_ij):
        """(E.x)_f at the local constrained dofs (f, n, x, y), x = physical coordinates of the nodal point."""
        if self._dof_coordinates is None:  # coordinates of the constrained nodal points, gathered once
            coordinates_inxyz = to_host(self.discretization.get_nodal_points_coordinates().s)
            self._dof_coordinates = self.xp.asarray(
                coordinates_inxyz[(slice(None),) + tuple(self._dofs_local[:, 1:].T)].T)  # [dof, j]
        macro_gradient_ij = self.xp.asarray(macro_gradient_ij, dtype=float)
        return self.xp.einsum('dj,dj->d', macro_gradient_ij[self._indices[0]], self._dof_coordinates)

    def _store_prescribed_values(self, values):
        self.prescribed_values = values
        self.prescribed_displacement_field.s[...] = 0
        self.impose_prescribed_values(self.prescribed_displacement_field)

    # ------------------------------------------------------------------
    # projections (in place)
    # ------------------------------------------------------------------
    def apply_free_node_projection(self, field_inxyz):
        """Q(u): zero the constrained dofs in place, free dofs are untouched. Cost O(nb constrained dofs).

        Ghost values are not updated (the operators communicate ghosts of their input)."""
        if not self.nb_local_constrained_dofs:
            return
        if self.device == 'gpu':
            self._zero_dofs_kernel(self._flat_indices, field_inxyz.s)
        else:
            field_inxyz.s[self._indices] = 0

    def apply_constrained_node_projection(self, field_inxyz):
        """P(u): keep the constrained dofs, zero the free dofs in place. Cost O(grid)."""
        constrained_values = field_inxyz.s[self._indices]
        field_inxyz.s[...] = 0
        field_inxyz.s[self._indices] = constrained_values

    def impose_prescribed_values(self, field_inxyz):
        """u = Q(u) + P(u_D): overwrite the constrained dofs with the prescribed values, update ghosts."""
        if self.nb_local_constrained_dofs:
            field_inxyz.s[self._indices] = self.prescribed_values
        self.discretization.fft.communicate_ghosts(field_inxyz)

    # ------------------------------------------------------------------
    # constrained linear system
    # ------------------------------------------------------------------
    def project_operator(self, K_fun):
        """
        Return ``hessp(x, Ax)`` applying Q K Q.

        K_fun(x, Ax) : unconstrained operator, writes K x into Ax.
        The search directions of CG already lie in range(Q), so Q(x) in place is a
        cheap safeguard and no copy of x is made.
        """

        def hessp(x, Ax):
            self.apply_free_node_projection(x)
            K_fun(x, Ax)
            self.apply_free_node_projection(Ax)

        return hessp

    def project_preconditioner(self, M_fun):
        """
        Return ``prec(r, z)`` applying Q M Q.

        M_fun(r, z) : unconstrained preconditioner, writes M r into z.
        The residual already lies in range(Q), so only the output is projected.
        """

        def prec(r, z):
            M_fun(r, z)
            self.apply_free_node_projection(z)

        return prec

    def apply_to_rhs(self, rhs_inxyz, K_fun):
        """
        rhs <- Q(rhs) - Q K P(u_D), in place.

        K_fun(x, Ax) : unconstrained operator, writes K x into Ax.
        """
        self.apply_free_node_projection(rhs_inxyz)
        K_fun(self.prescribed_displacement_field, self._K_u_D_field)
        self.apply_free_node_projection(self._K_u_D_field)
        rhs_inxyz.s[...] -= self._K_u_D_field.s

    # ------------------------------------------------------------------
    # reactions, and the fixed unknowns for direct solvers
    # ------------------------------------------------------------------
    def reactions(self, K_fun, u_inxyz, forces_inxyz=None, name=None):
        """
        The reactions ``P(K u - f)``: the forces that the constraints exert at the constrained dofs (zero on the
        free dofs), e.g. the contact forces of an obstacle or the support forces of a clamp.

        K_fun(x, Kx) : operator that writes ``K x`` (or the internal forces of a nonlinear problem) into Kx.
        u_inxyz : the solution, with the prescribed values (:meth:`impose_prescribed_values`).
        forces_inxyz : the external forces ``f`` (default none).
        Returns a field of the unknown size (name ``<name of the constraints>_reactions``).
        """
        reactions = self.discretization.get_unknown_size_field(name=name or self.name + '_reactions')
        K_fun(u_inxyz, reactions)
        if forces_inxyz is not None:
            reactions.s[...] -= forces_inxyz.s
        self.apply_constrained_node_projection(reactions)
        return reactions

    @property
    def fixed_unknowns(self):
        """The constrained dofs as indices into ``field.s.ravel()`` of the local subdomain (numpy): the ``fixed``
        unknowns of a solver that works on flat arrays (e.g. :func:`muFFTTO.solvers_nonlinear.trust_region_exact`;
        their values: :meth:`impose_prescribed_values` on the start point)."""
        if not self.nb_local_constrained_dofs:
            return np.zeros(0, dtype=np.intp)
        return np.ravel_multi_index(tuple(np.asarray(self._dofs_local).T), self._shape)

    def __repr__(self):
        return (f"{self.__class__.__name__}(name='{self.name}', "
                f"nb_constrained_dofs={self.nb_constrained_dofs}, device='{self.device}')")


# ----------------------------------------------------------------------------------------------------------------------
# faces of a body (muFFTTO.domain.Domain)
# ----------------------------------------------------------------------------------------------------------------------
def body_pixel_mask(discretization):
    """Boolean mask ``[x, y(, z)]`` of the local pixels that belong to the body (numpy; every pixel of a periodic
    cell, the pixels inside the void frame of a :class:`muFFTTO.domain.Domain`)."""
    icoords = np.asarray(to_host(discretization.fft.icoords))                  # global pixel index [dim, x, y(, z)]
    mask = np.ones(icoords.shape[1:], dtype=bool)
    for axis, (offset, size) in enumerate(zip(discretization.body_pixel_offset, discretization.nb_body_pixels)):
        mask &= (icoords[axis] >= offset) & (icoords[axis] < offset + size)
    return mask


def _node_indices(discretization):
    """Global position of every local node in pixel units ``[dim, n, x, y(, z)]`` (node n of pixel i at i + o_n)."""
    icoords = np.asarray(to_host(discretization.fft.icoords)).astype(float)
    dim = discretization.domain_dimension
    with discretization.regular_grid():
        coordinates = np.asarray(to_host(discretization.get_nodal_points_coordinates().s))    # [dim, n, x, y(, z)]
    first_pixel = coordinates[(slice(None), slice(None)) + (0,) * dim]
    offsets = (first_pixel - first_pixel[:, :1]) / np.asarray(discretization.pixel_size)[:, None]   # [dim, n]
    return icoords[:, np.newaxis] + offsets[(...,) + (np.newaxis,) * dim]


def face_node_mask(discretization, face, through_void=False):
    """Boolean mask ``[n, x, y(, z)]`` of the local nodes on the plane of a face of the body (numpy).

    Parameters
    ----------
    discretization : muFFTTO.discretization.Discretization
        On a :class:`muFFTTO.domain.Domain` whose ``face`` is not periodic.
    face : str
        ``'left'``, ``'right'``, ``'bottom'``, ``'top'``, ``'back'`` or ``'front'``.
    through_void : bool, optional
        False (default): the nodes of the face of the body, its edges included. True: the whole grid plane of the
        face, through the void frame.
    """
    domain = discretization.domain
    axis, side = domain.face_axis(face)
    if domain.boundaries[face] == 'periodic':
        raise ValueError(f'Face {face!r} is periodic: it has no nodes of its own')
    position = _node_indices(discretization)                                   # [dim, n, x, y(, z)]
    plane = discretization.body_pixel_offset[axis] + side * discretization.nb_body_pixels[axis]
    mask = np.abs(position[axis] - plane) < 1e-6
    if not through_void:
        for other in range(discretization.domain_dimension):
            if other != axis and other not in domain.periodic_axes:
                lower = discretization.body_pixel_offset[other]
                upper = lower + discretization.nb_body_pixels[other]
                mask &= (position[other] > lower - 1e-9) & (position[other] < upper + 1e-9)
    return mask


def void_node_mask(discretization):
    """Boolean mask ``[n, x, y(, z)]`` of the local nodes that touch no pixel of the body (numpy): the nodes inside
    the void frame of a :class:`muFFTTO.domain.Domain`. They carry no stiffness; a direct solver needs them fixed
    (``boundary_constraints(fix_void_nodes=True)``), CG does not."""
    position = _node_indices(discretization)                                   # [dim, n, x, y(, z)]
    inside = np.ones(position.shape[1:], dtype=bool)
    for axis in range(discretization.domain_dimension):
        if axis not in discretization.domain.periodic_axes:
            lower = discretization.body_pixel_offset[axis]
            upper = lower + discretization.nb_body_pixels[axis]
            inside &= (position[axis] > lower - 1e-9) & (position[axis] < upper + 1e-9)
    return ~inside


def boundary_constraints(discretization, prescribed=None, extra_mask=None, extra_values=0.0, fix_void_nodes=False,
                         name='boundary_constraints'):
    """The constraints of the clamped and sliding faces of the body, a :class:`NodalConstraints`.

    Every such face fixes its whole grid plane, through the void frame (zero stiffness: the same problem; the
    fixed set is a set of full planes, see the module docstring). A clamped face fixes all components (or the
    temperature), a sliding face the component normal to it. Nodes shared by two faces (edges) take the value of the
    later face in the order left, right, bottom, top, back, front.

    The fixed nodes are given by their indices, so the constraints hold on every grid. On an adapted grid a clamped
    face may be curved, but a sliding face must stay a plane normal to its axis (its nodes move only within the
    plane), else the fixed component is not the normal one: checked here, for the grid of this call.

    Parameters
    ----------
    discretization : muFFTTO.discretization.Discretization
        On a :class:`muFFTTO.domain.Domain` with at least one clamped or sliding face.
    prescribed : dict, optional
        ``face: value``. Clamped face: the displacement vector of the face (or the temperature), sliding face: its
        normal displacement. Default 0 on every face. Change later with
        :meth:`NodalConstraints.set_prescribed_values`.
    extra_mask : array_like of bool, optional
        Further prescribed dofs, e.g. the nodes in contact with a rigid obstacle: broadcastable to
        ``[f, n, x, y(, z)]`` of the local subdomain (a node mask ``[n, x, y(, z)]`` fixes all components).
    extra_values : float or array_like, optional
        Their values, broadcastable to ``[f, n, x, y(, z)]`` (default 0); they win over a face at shared dofs.
    fix_void_nodes : bool, optional
        Also fix (to 0) the nodes that touch no pixel of the body (:func:`void_node_mask`): they have no stiffness,
        which a direct solver cannot handle (CG can).
    name : str, optional
        Prefix of the work fields.
    """
    domain = discretization.domain
    if extra_mask is None and not any(kind in ('clamped', 'sliding') for kind in domain.boundaries.values()):
        raise ValueError('The domain has no clamped or sliding face (and no extra_mask)')
    prescribed = dict(prescribed or {})
    shape = tuple(discretization.unknown_size)                                 # [f, n, x, y(, z)]
    mask = np.zeros(shape, dtype=bool)
    values = np.zeros(shape)
    if fix_void_nodes:
        mask |= void_node_mask(discretization)[np.newaxis]
    for face in domain.faces(discretization.domain_dimension):
        kind = domain.boundaries[face]
        if kind not in ('clamped', 'sliding'):
            if face in prescribed:
                raise ValueError(f'Face {face!r} is {kind!r}: it has no prescribed value')
            continue
        if kind == 'sliding' and discretization.grid.is_adapted:
            _check_planar(discretization, face)
        plane = face_node_mask(discretization, face, through_void=True)       # [n, x, y(, z)]
        components = list(range(shape[0])) if kind == 'clamped' else [domain.face_axis(face)[0]]
        value = np.broadcast_to(np.asarray(prescribed.get(face, 0.0), dtype=float), (len(components),))
        for component, component_value in zip(components, value):
            mask[component] |= plane
            values[component][plane] = component_value
    if extra_mask is not None:
        extra = np.broadcast_to(np.asarray(to_host(extra_mask), dtype=bool), shape)
        mask |= extra
        values = np.where(extra, np.broadcast_to(np.asarray(to_host(extra_values), dtype=float), shape), values)
    return NodalConstraints.from_mask(discretization, constrained_mask=mask, prescribed_values=values, name=name)


def _check_planar(discretization, face):
    """A sliding face fixes the displacement along its axis: on an adapted grid its nodes must stay in one plane
    normal to the axis."""
    x, _, _ = face_nodes(discretization, face)
    axis, _ = discretization.domain.face_axis(face)
    if np.ptp(x[axis]) > 1e-8 * discretization.pixel_size[axis]:
        raise ValueError(f'The sliding face {face!r} is not a plane normal to axis {axis} on the adapted grid: its '
                         'nodes may move only within the plane')


def boundary_forces(discretization, tractions, name='boundary_forces'):
    """The consistent nodal forces of tractions on faces of the body, a field of the unknown size.

    Every node ``a`` of a face gets ``f_a = int N_a t dA``, the integral over the physical face (on an adapted grid
    the face where its nodes are, see :func:`face_nodes`). The face is cut into cells by its nodes (segments in 2D,
    bilinear quadrilaterals in 3D), ``N_a`` is the linear (bilinear) function of the cell that is 1 at node ``a``,
    and each cell is integrated with 2 Gauss points per direction: exact for a linear traction on a straight face.
    A constant traction ``t`` gives forces that sum to ``t`` times the area of the face. Elements with one node per
    pixel.

    Parameters
    ----------
    discretization : muFFTTO.discretization.Discretization
        On a :class:`muFFTTO.domain.Domain`.
    tractions : dict
        ``face: t`` on free or sliding faces; ``t`` the force per area (conductivity: the flux into the body), either
        constant, a vector of ``d`` components (elasticity) or a number (conductivity), or a function ``t(x)`` of the
        physical position ``x [dim, ...]`` (numpy) that returns the components (each a number or an array of the
        shape of ``x[0]``).
    name : str, optional
        Name of the returned field (overwritten at every call with that name).
    """
    if discretization.nb_nodes_per_pixel != 1:
        raise NotImplementedError('boundary_forces: elements with one node per pixel')
    domain = discretization.domain
    xp = cupy if discretization.device == 'gpu' else np
    forces = discretization.get_unknown_size_field(name=name)
    forces.s[...] = 0.0
    nb_components = int(discretization.unknown_size[0])
    for face, traction in tractions.items():
        kind = domain.boundaries[face]
        if kind not in ('free', 'sliding'):
            raise ValueError(f'Face {face!r} is {kind!r}: tractions act on free or sliding faces')
        x, on_face, place = face_nodes(discretization, face)
        face_forces = _integrate_over_face_cells(x, traction, nb_components)        # [f, m_1(, m_2)]
        for j, axis in enumerate(_tangential_axes(discretization, face)):
            if axis in domain.periodic_axes:            # the first node, repeated at the end: one node
                along = np.moveaxis(face_forces, j + 1, 0)
                along[0] += along[-1]
                face_forces = np.moveaxis(along[:-1], 0, j + 1)
        local_forces = face_forces[(slice(None),) + place]                          # [f, local nodes of the face]
        for component in range(nb_components):
            forces.s[component, 0][xp.asarray(on_face)] += xp.asarray(local_forces[component])
    discretization.fft.communicate_ghosts(forces)
    return forces


def _tangential_axes(discretization, face):
    axis, _ = discretization.domain.face_axis(face)
    return [other for other in range(discretization.domain_dimension) if other != axis]


def face_nodes(discretization, face):
    """The nodes of a face of the body, where they are: the whole face on every MPI rank (numpy).

    Returns
    -------
    x : array ``[dim, m_1(, m_2)]``
        The physical positions of the nodes of the face (on an adapted grid ``x = X + d``), as a grid over the
        axes of the face in increasing order, so that the cells of the face lie between neighbouring entries. An axis
        of the face that is periodic has all its ``N`` nodes and the first one again, one period further
        (``m = N + 1``); an axis with faces of its own has the ``n + 1`` nodes of the ``n`` pixels of the body.
    on_face : array of bool ``[x, y(, z)]``
        The local nodes of the face (the first node of their pixel), as :func:`face_node_mask`.
    place : tuple of int arrays
        The place of every local node of the face in ``x``, in the order of ``on_face``: ``x[(slice(None),) +
        place]`` are their positions.
    """
    disc = discretization
    dim = disc.domain_dimension
    on_face = face_node_mask(disc, face)[0]
    index = np.asarray(to_host(disc.fft.icoords))[:, on_face]                         # [dim, k], global
    position = np.asarray(to_host(disc.get_nodal_points_coordinates().s))[:, 0][:, on_face]
    if disc.communicator.size > 1:
        comm = disc.communicator.mpi4py_comm
        all_index = np.concatenate(comm.allgather(index), axis=1)
        all_position = np.concatenate(comm.allgather(position), axis=1)
    else:
        all_index, all_position = index, position
    tangential = _tangential_axes(disc, face)
    start, shape = [], []                                # the face as a grid over its axes
    for axis in tangential:
        if axis in disc.domain.periodic_axes:
            start.append(0)
            shape.append(disc.nb_of_pixels_global[axis] + 1)
        else:
            start.append(disc.body_pixel_offset[axis])
            shape.append(disc.nb_body_pixels[axis] + 1)
    x = np.full((dim,) + tuple(shape), np.nan)
    x[(slice(None),) + tuple(all_index[axis] - s for axis, s in zip(tangential, start))] = all_position
    for j, axis in enumerate(tangential):
        if axis in disc.domain.periodic_axes:            # the first node again, one period further along the axis
            period = np.zeros((dim,) + (1,) * (dim - 2))
            period[axis] = disc.pixel_size[axis] * disc.nb_of_pixels_global[axis]
            along = np.moveaxis(x, j + 1, 0)             # a view of x, [m_j, dim, ...]
            along[-1] = along[0] + period
    if np.isnan(x).any():
        raise RuntimeError(f'face_nodes: nodes of face {face!r} are missing')
    place = tuple(index[axis] - s for axis, s in zip(tangential, start))
    return x, on_face, place


GAUSS_POINTS_01 = ((1 - 1 / np.sqrt(3)) / 2, (1 + 1 / np.sqrt(3)) / 2)    # 2-point Gauss on [0, 1], weights 1/2


def _integrate_over_face_cells(x, traction, nb_components):
    """``f_a = sum over the cells of int N_a t dA`` for the nodes ``x [dim, m_1(, m_2)]`` of a face, whose cells lie
    between neighbouring nodes; returns ``[nb_components, m_1(, m_2)]``.

    A cell with the corners ``x_e`` (``e`` in ``{0, 1}^k``, ``k`` = 1 or 2 the dimension of the face) is the image of
    the unit square (segment) ``xi`` under ``x(xi) = sum_e N_e(xi) x_e`` with the multilinear ``N_e``; its area
    element is ``|dx/dxi|`` (2D) or ``|dx/dxi_1 x dx/dxi_2|`` (3D)."""
    k = x.ndim - 1
    cells = tuple(m - 1 for m in x.shape[1:])
    corners = list(itertools.product((0, 1), repeat=k))
    at_corner = {e: tuple(slice(o, o + n) for o, n in zip(e, cells)) for e in corners}   # cells -> corner e
    corner_x = {e: x[(slice(None),) + at_corner[e]] for e in corners}                     # [dim, cells]
    forces = np.zeros((nb_components,) + x.shape[1:])
    for xi in itertools.product(GAUSS_POINTS_01, repeat=k):
        N = {e: np.prod([xi[j] if e[j] else 1 - xi[j] for j in range(k)]) for e in corners}
        dN = {e: [np.prod([(1.0 if e[j] else -1.0) if j == i else (xi[j] if e[j] else 1 - xi[j]) for j in range(k)])
                  for i in range(k)] for e in corners}
        point = sum(N[e] * corner_x[e] for e in corners)                                  # [dim, cells]
        tangents = [sum(dN[e][i] * corner_x[e] for e in corners) for i in range(k)]
        if k == 1:
            area_element = np.linalg.norm(tangents[0], axis=0)
        else:
            area_element = np.linalg.norm(np.cross(tangents[0], tangents[1], axis=0), axis=0)
        t = _traction_values(traction, point, nb_components)                              # [f, cells]
        for e in corners:
            forces[(slice(None),) + at_corner[e]] += 0.5 ** k * N[e] * area_element * t
    return forces


def _traction_values(traction, points, nb_components):
    """The traction (constant or a function of the position) at the points ``[dim, ...]``, ``[nb_components, ...]``."""
    value = traction(points) if callable(traction) else traction
    components = [value] if nb_components == 1 else value
    if np.isscalar(components) or len(components) != nb_components:
        raise ValueError(f'A traction needs {nb_components} components')
    return np.stack([np.broadcast_to(np.asarray(c, dtype=float), points.shape[1:]) for c in components])
