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
nodal forces of constant tractions on the faces.

Efficiency
----------
The constrained dofs are converted once to integer indices into the local
subdomain (``field.s``), on the device of the field (numpy / cupy). Q only
touches the constrained dofs, so its cost is O(nb constrained dofs), not
O(grid). On the GPU a single scatter kernel is used (CuPy fancy-index setitem
launches several kernels, ~10x slower).
"""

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
        discretization : muFFTTO.domain.Discretization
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
        discretization : muFFTTO.domain.Discretization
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
    discretization : muFFTTO.domain.Discretization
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


def boundary_constraints(discretization, prescribed=None, name='boundary_constraints'):
    """The constraints of the clamped and sliding faces of the body, a :class:`NodalConstraints`.

    Every such face fixes its whole grid plane, through the void frame (zero stiffness: the same problem; the
    fixed set is a set of full planes, see the module docstring). A clamped face fixes all components (or the
    temperature), a sliding face the component normal to it. Nodes shared by two faces (edges) take the value of the
    later face in the order left, right, bottom, top, back, front.

    Parameters
    ----------
    discretization : muFFTTO.domain.Discretization
        On a :class:`muFFTTO.domain.Domain` with at least one clamped or sliding face.
    prescribed : dict, optional
        ``face: value``. Clamped face: the displacement vector of the face (or the temperature), sliding face: its
        normal displacement. Default 0 on every face. Change later with
        :meth:`NodalConstraints.set_prescribed_values`.
    name : str, optional
        Prefix of the work fields.
    """
    domain = discretization.domain
    if not any(kind in ('clamped', 'sliding') for kind in domain.boundaries.values()):
        raise ValueError('The domain has no clamped or sliding face')
    prescribed = dict(prescribed or {})
    shape = tuple(discretization.unknown_size)                                 # [f, n, x, y(, z)]
    mask = np.zeros(shape, dtype=bool)
    values = np.zeros(shape)
    for face in domain.faces(discretization.domain_dimension):
        kind = domain.boundaries[face]
        if kind not in ('clamped', 'sliding'):
            if face in prescribed:
                raise ValueError(f'Face {face!r} is {kind!r}: it has no prescribed value')
            continue
        plane = face_node_mask(discretization, face, through_void=True)       # [n, x, y(, z)]
        components = list(range(shape[0])) if kind == 'clamped' else [domain.face_axis(face)[0]]
        value = np.broadcast_to(np.asarray(prescribed.get(face, 0.0), dtype=float), (len(components),))
        for component, component_value in zip(components, value):
            mask[component] |= plane
            values[component][plane] = component_value
    return NodalConstraints.from_mask(discretization, constrained_mask=mask, prescribed_values=values, name=name)


def boundary_forces(discretization, tractions, name='boundary_forces'):
    """The consistent nodal forces of constant tractions on faces of the body, a field of the unknown size.

    The traction ``t`` (force per area; conductivity: the normal flux into the body) acts on the face of the body,
    of area ``A``; every pixel face on it passes ``t`` times its area in equal parts to its corners, so the forces
    sum to ``t A``. Elements with one node per pixel on the regular grid.

    Parameters
    ----------
    discretization : muFFTTO.domain.Discretization
        On a :class:`muFFTTO.domain.Domain`.
    tractions : dict
        ``face: t``, ``t`` a vector of ``d`` components (elasticity) or a number (conductivity), on free or sliding
        faces.
    name : str, optional
        Name of the returned field (overwritten at every call with that name).
    """
    if discretization.nb_nodes_per_pixel != 1:
        raise NotImplementedError('boundary_forces: elements with one node per pixel')
    if discretization.grid.is_adapted:
        raise NotImplementedError('boundary_forces: the faces of an adapted grid are not implemented yet')
    domain = discretization.domain
    forces = discretization.get_unknown_size_field(name=name)
    forces.s[...] = 0.0
    nb_components = int(discretization.unknown_size[0])
    position = _node_indices(discretization)[:, 0]                             # [dim, x, y(, z)], node n = 0
    for face, traction in tractions.items():
        kind = domain.boundaries[face]
        if kind not in ('free', 'sliding'):
            raise ValueError(f'Face {face!r} is {kind!r}: tractions act on free or sliding faces')
        traction = np.broadcast_to(np.asarray(traction, dtype=float), (nb_components,))
        axis, _ = domain.face_axis(face)
        on_face = face_node_mask(discretization, face)[0]                       # [x, y(, z)]
        area = np.where(on_face, 1.0, 0.0)                                     # the area of the face of every node
        for other in range(discretization.domain_dimension):
            if other == axis:
                continue
            h = discretization.pixel_size[other]
            if other in domain.periodic_axes:
                area = area * h
            else:                                       # trapezoid: half a pixel at the edges of the face
                lower = discretization.body_pixel_offset[other]
                upper = lower + discretization.nb_body_pixels[other]
                edge = (np.abs(position[other] - lower) < 1e-6) | (np.abs(position[other] - upper) < 1e-6)
                area = area * np.where(edge, 0.5 * h, h)
        xp = cupy if discretization.device == 'gpu' else np
        for component in range(nb_components):
            forces.s[component, 0] += xp.asarray(traction[component] * area)
    discretization.fft.communicate_ghosts(forces)
    return forces
