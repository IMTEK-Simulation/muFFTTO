"""The physical problem: a periodic unit cell, or a body whose faces are periodic, free, clamped or sliding.

* :class:`PeriodicUnitCell` -- dimension, size of the periodic cell and the type of physics ('conductivity' = scalar
  unknown, 'elasticity' = vector unknown), which fixes the tensor shapes of the unknown, its gradient and the material
  tangent.
* :class:`Domain` -- a body whose faces are periodic, free, clamped or sliding. The discretization surrounds it with a
  void frame on the faces that are not periodic (:meth:`Domain.periodic_cell`) and computes on that periodic cell
  (:mod:`muFFTTO.constraints` for the clamps and the forces on the faces).

Both are discretized by :class:`muFFTTO.discretization.Discretization`, also importable from here
(``domain.Discretization``).
"""
import numpy as np


class PeriodicUnitCell:
    """Physical description of a periodic unit cell (representative volume).

    Stores the geometry (dimension, size, volume) and the physics type, which
    determines the tensor shapes used by :class:`muFFTTO.discretization.Discretization`:

    ============== ============== ============== ======================
    problem_type   unknown_shape  gradient_shape material_data_shape
    ============== ============== ============== ======================
    conductivity   [1]            [1, d]         [d, d]
    elasticity     [d]            [d, d]         [d, d, d, d]
    ============== ============== ============== ======================

    Attributes
    ----------
    name : str
    domain_dimension : int
        Spatial dimension ``d`` (= ``len(domain_size)``).
    domain_size : ndarray of float, shape (d,)
        Edge lengths of the (rectangular) cell.
    domain_volume : float
        ``prod(domain_size)``, used to turn integrals into volume averages.
    problem_type : str
    unknown_shape, gradient_shape, material_data_shape : ndarray of int
        Component shapes, see table above.
    displacement_shape, temperature_shape, scalar_shape : ndarray of int
        Convenience shapes ``[d]``, ``[1]``, ``[1]``.
    """

    def __init__(self, name='my_unit_cell', domain_size=None, problem_type='conductivity'):
        """Initialize a periodic unit cell.

        Parameters
        ----------
        name : str, optional
            Name identifier for the unit cell (default ``'my_unit_cell'``).
        domain_size : array-like of float, shape (d,)
            Physical size of the domain in each dimension. Its length defines
            the spatial dimension ``d``. Must be given (``None`` fails).
        problem_type : str, optional
            Type of physics problem: ``'conductivity'`` (scalar unknown,
            e.g. temperature) or ``'elasticity'`` (vector unknown,
            displacement). Default ``'conductivity'``.

        Raises
        ------
        ValueError
            If problem_type is not 'conductivity' or 'elasticity'
        """
        self.name = name
        self.domain_dimension = len(domain_size)
        self.domain_size = np.asarray(domain_size, dtype=float)
        self.domain_volume = np.prod(self.domain_size)

        self.problem_type = problem_type
        if not problem_type in ['conductivity', 'elasticity']:
            raise ValueError(
                'Unrecognised physical problem type {}. Choose from ' \
                ': conductivity, or elasticity'.format(problem_type))

        if problem_type == 'conductivity':
            # temperature is a single scalar
            self.unknown_shape = np.array([1], dtype=int)
            self.gradient_shape = np.array([1, self.domain_dimension],
                                           dtype=int)  # temp. gradient is a vector of d components
            self.material_data_shape = np.array([self.domain_dimension, self.domain_dimension],
                                                dtype=int)  # mat. data matrix a  of dxd components

        elif problem_type == 'elasticity':
            # displacement is a vector of d components
            self.unknown_shape = np.array([self.domain_dimension], dtype=int)
            self.gradient_shape = np.array([self.domain_dimension, self.domain_dimension],
                                           dtype=int)  # gradient  matrix of d x d components
            self.material_data_shape = np.array(
                [self.domain_dimension, self.domain_dimension, self.domain_dimension, self.domain_dimension],
                dtype=int)  # mat. data tensor  of dxdxdxd components

        self.displacement_shape = np.array([self.domain_dimension], dtype=int)
        self.temperature_shape = np.array([1], dtype=int)
        self.scalar_shape = np.array([1], dtype=int)

        # a periodic cell: every face is periodic, no void frame (see Domain)
        self.boundaries = {face: 'periodic' for face in Domain.faces(self.domain_dimension)}
        self.periodic_axes = list(range(self.domain_dimension))
        self.void_thickness = 0.0

    def periodic_cell(self, nb_pixels):
        """The periodic cell of the computation for ``nb_pixels`` pixels of the body: ``(cell, nb_cell_pixels,
        nb_void)``. A periodic unit cell is its own periodic cell, without a void frame (``nb_void`` all zero)."""
        return self, tuple(nb_pixels), (0,) * self.domain_dimension


class Domain(PeriodicUnitCell):
    """A body ``[0, L_x] x [0, L_y] (x [0, L_z])`` whose faces are periodic, free or clamped.

    The discretization (:class:`muFFTTO.discretization.Discretization`) computes on a periodic cell: the body
    surrounded by a void frame (zero stiffness) of the physical thickness ``void_thickness`` on every face that is not
    periodic (:meth:`periodic_cell`). The void separates the body from its periodic images, so those faces are free
    unless they are clamped (constraints on their nodes,
    :meth:`~muFFTTO.discretization.Discretization.boundary_constraints`). Forces on the faces:
    :meth:`~muFFTTO.discretization.Discretization.boundary_forces`. A :class:`PeriodicUnitCell` is a domain with all
    faces periodic.

    Parameters
    ----------
    domain_size : array-like of float, shape (d,)
        The size of the body.
    problem_type : str
        ``'conductivity'`` or ``'elasticity'``.
    boundaries : dict, optional
        ``face: kind`` with the faces ``'left'`` / ``'right'`` (x), ``'bottom'`` / ``'top'`` (y) and ``'back'`` /
        ``'front'`` (z) and the kinds

        * ``'periodic'`` -- the body continues periodically (both faces of the axis periodic),
        * ``'free'`` -- no constraint (a traction from ``boundary_forces``, else traction free),
        * ``'clamped'`` -- the value is prescribed on the face (zero unless set): all displacement components, or
          the temperature,
        * ``'sliding'`` -- elasticity: the normal displacement is prescribed, the face slides freely in its plane
          (a symmetry plane).

        A face that is not given is periodic, unless the opposite face is given as non-periodic: then it is free.
    void_thickness : float, optional
        Thickness of the void frame on every face that is not periodic (physical units; at least one pixel). Needed
        if a face is not periodic. The frame decouples the body from its periodic images; a frame of a fixed
        physical thickness keeps the convergence of CG independent of the pixel size.
    name : str, optional

    Attributes
    ----------
    boundaries : dict
        The kind of every face.
    periodic_axes : list of int
        The axes whose two faces are periodic (no frame).
    """

    _FACES = {'left': (0, 0), 'right': (0, 1), 'bottom': (1, 0), 'top': (1, 1), 'back': (2, 0), 'front': (2, 1)}
    KINDS = ('periodic', 'free', 'clamped', 'sliding')

    def __init__(self, domain_size, problem_type='conductivity', boundaries=None, void_thickness=None,
                 name='my_domain'):
        super().__init__(name=name, domain_size=domain_size, problem_type=problem_type)
        faces = self.faces(self.domain_dimension)
        boundaries = dict(boundaries or {})
        for face, kind in boundaries.items():
            if face not in faces:
                raise ValueError(f'Unknown face {face!r} of a {self.domain_dimension}D domain; choose from {faces}')
            if kind not in self.KINDS:
                raise ValueError(f'Unknown boundary {kind!r} of face {face!r}; choose from {self.KINDS}')
            if kind == 'sliding' and problem_type != 'elasticity':
                raise ValueError("'sliding' faces need problem_type='elasticity'")
        for face in faces:                      # a face that is not given: periodic, or free opposite a given one
            if face not in boundaries:
                opposite = boundaries.get(self.opposite_face(face), 'periodic')
                boundaries[face] = 'periodic' if opposite == 'periodic' else 'free'
        for face in faces:
            if (boundaries[face] == 'periodic') != (boundaries[self.opposite_face(face)] == 'periodic'):
                raise ValueError(f'Face {face!r} is {boundaries[face]!r}, the opposite face '
                                 f'{self.opposite_face(face)!r} {boundaries[self.opposite_face(face)]!r}: '
                                 'both faces of an axis are periodic, or none')
        self.boundaries = boundaries
        self.periodic_axes = [axis for axis in range(self.domain_dimension)
                              if boundaries[faces[2 * axis]] == 'periodic']
        if len(self.periodic_axes) < self.domain_dimension:
            if void_thickness is None or not void_thickness > 0:
                raise ValueError('A domain with faces that are not periodic needs void_thickness > 0')
            self.void_thickness = float(void_thickness)

    def periodic_cell(self, nb_pixels):
        """The periodic cell of the computation for ``nb_pixels`` pixels of the body: ``(cell, nb_cell_pixels,
        nb_void)``.

        The body surrounded by a void frame of ``nb_void = ceil(void_thickness / h)`` pixels (at least one) on both
        faces of every axis that is not periodic; ``cell`` is the :class:`PeriodicUnitCell` of the body and its frame,
        ``nb_cell_pixels = nb_pixels + 2 nb_void``.
        """
        if len(self.periodic_axes) == self.domain_dimension:
            return super().periodic_cell(nb_pixels)
        body_pixel_size = self.domain_size / np.asarray(nb_pixels)
        nb_void = tuple(0 if axis in self.periodic_axes
                        else max(1, int(np.ceil(self.void_thickness / body_pixel_size[axis] - 1e-9)))
                        for axis in range(self.domain_dimension))
        nb_cell_pixels = tuple(n + 2 * v for n, v in zip(nb_pixels, nb_void))
        cell = PeriodicUnitCell(name=self.name, domain_size=body_pixel_size * np.asarray(nb_cell_pixels),
                                problem_type=self.problem_type)
        return cell, nb_cell_pixels, nb_void

    @classmethod
    def faces(cls, dim):
        """The faces of a ``dim``-dimensional domain, two per axis: ``['left', 'right', 'bottom', 'top'(, ...)]``"""
        return [face for face, (axis, _) in cls._FACES.items() if axis < dim]

    @classmethod
    def face_axis(cls, face):
        """``(axis, side)`` of a face, side 0 at the lower and 1 at the upper end of the axis"""
        return cls._FACES[face]

    @classmethod
    def opposite_face(cls, face):
        axis, side = cls._FACES[face]
        return next(other for other, (a, s) in cls._FACES.items() if a == axis and s != side)


# the discretization of a cell or a domain, also domain.Discretization (it lived here before the split)
from muFFTTO.discretization import Discretization  # noqa: E402,F401
