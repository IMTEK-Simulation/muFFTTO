"""
grid_adaptation.py
==================
Conformal (interface-fitted) periodic grids for FFT-based solvers.

The grid keeps its topology (nx x ny pixels = bilinear elements, periodic); only
the nodes move, ``x = phi(X) = X + d_g(X)``, so that element edges follow the
interface between two phases. A solver keeps its unknowns, FFT and
preconditioner on the regular grid ``X`` and pulls its operators back with
``F_g = I + grad_X d_g`` and ``J_g = det F_g`` at the quadrature points; this
needs ``J_g > 0`` at the (2 x 2 Gauss) quadrature points only, so elements may
degenerate towards triangles (three nodes on one line).

Usage with a discretization (``grid='adapted'``, see :mod:`muFFTTO.grids`): every
method gives the vertex coordinates ``x`` and the phase of the local pixels, and
the grid of the discretization is moved to them::

    from muFFTTO import domain, grid_adaptation
    disc = domain.Discretization(cell, nb_of_pixels_global=(64, 64),
                                 element_type='bilinear_rectangle', grid='adapted')
    x, phase = grid_adaptation.zecevic(disc, geometry='sinusoidal_ligaments')
    disc.grid.set_grid_deformation(x, phase=phase)

Under MPI every rank computes the part of the grid of its own pixels: its
vertices with one layer of ghost vertices (exchanged after every step) and an
image of the interface around its part (:class:`_Part`). Decisions about the
whole grid (corners, releases, convergence) are taken by all ranks together, so
the grid is the same on any number of ranks. :func:`gather` collects the parts
on rank 0 (for plots).

On its own, the whole grid on one process, on the unit cell::

    d_g, phase, info = grid_adaptation.adapt_grid((64, 64), 'sinusoidal_ligaments', method='zecevic')

``geometry`` is a name from :func:`muFFTTO.geometry.available` (with
``geometry_parameters``) or a callable ``phase(points)`` returning 0 / 1 at
points ``[2, ...]`` of the unit cell ``[0, 1)^2`` (periodic).

Methods
-------
``'zecevic'``
    Spring-based conformal grid of Zecevic, Lebensohn, Capolungo, Mech. Mater.
    212 (2026) 105512. Every pixel keeps the phase of its centre on the regular
    grid; the nodes on the resulting staircase boundary are moved onto the true
    interface:

    1. boundary chains: grid edges between pixels of different phase; nodes
       with more than two such edges and nodes at sharp corners of the
       interface (detected on its contour, here an addition to the paper) are
       vertices and stay fixed (corners: moved onto the corner);
    2. boundary nodes: Jacobi iterations of springs along the chains (with
       rest length 0: each node moves to the mean of its two chain neighbours,
       step ``relaxation``) followed by a projection onto the interface (signed
       distance image; exact by bisection at the end), until the update is
       below ``tolerance`` h; this distributes the nodes evenly along the curve
       (paper Fig. 2);
    3. interior nodes: weighted springs ``k / (dist + a)^b`` with ``dist`` the
       L1 (grid) distance to the boundary (paper Eq. 14), boundary fixed; the
       springs act on the node displacement, so the regular grid is their
       equilibrium and only the moves of the boundary spread into the interior;
    4. safeguard: J at the Gauss points >= ``min_jacobian`` h^2 (paper: det F
       of the voxel >= 0.01); a move that violates it is undone within the
       iteration. The corners of an element are not checked, so elements may
       become triangles or slightly non-convex (needed where a wedge of one
       phase is narrower than a pixel).

    The boundary and corner nodes move gradually (step ``relaxation`` h) while
    the interior relaxes in every iteration; single-pixel features are flipped
    to the other phase first.

    Since no pixel changes phase, no element is cut by the interface after
    the projection (up to the curvature within one element).

``'snap'``
    Nodes snapped onto the interface: detected corners get the nearest node,
    every grid edge crossed by the interface moves its closer end node along
    the edge onto the crossing; the other nodes are relaxed (Laplace). The
    phase of an element is the majority of its area. Cheaper, but elements
    crossed diagonally by the interface stay cut.

Array layout as in muFFTTO: nodal fields ``[xy, x, y]``, node ``(i, j)`` at
``X = (i, j) h``; pixel ``(i, j)`` has the corners ``(i, j), (i+1, j), (i, j+1),
(i+1, j+1)`` (periodic). ``d_g`` is ``[2, nx, ny]``, ``phase`` ``[nx, ny]``.
Grids of ``nx x ny`` square pixels on the cell ``(nx, ny) / max(nx, ny)`` (the
unit cell for a square grid), stretched to the cell of a discretization.

Bodies with faces (:class:`muFFTTO.domain.Domain`): :func:`zecevic` and
:func:`snap` take the geometry on the body, keep the void frame where it is and
let the nodes of a face slide along it (``boundary='sliding'``: the face stays
planar, as a sliding face needs) or keep them (``'fixed'``); internally the
fixed components of the node displacement (``adapt_grid(fixed_components=...)``).
"""
import hashlib
import itertools
import os

import numpy as np
from mpi4py import MPI
from scipy import ndimage

from muFFTTO import geometry as geometry_library
from muFFTTO import io_utils, tensor_operations

__all__ = ['zecevic', 'snap', 'graded', 'graded_axis', 'pixel_phase', 'gather', 'image_geometry', 'otsu_threshold',
           'adapt_grid', 'grid_quality', 'plot_grid', 'METHODS']

GAUSS = 0.5 - 0.5 / np.sqrt(3.0)          # 2-point Gauss abscissae in [0, 1]: GAUSS, 1 - GAUSS


# ---------------------------------------------------------------------------
# The part of the grid of one MPI rank
# ---------------------------------------------------------------------------
NEIGHBOURS = ((1, 0), (-1, 0), (0, 1), (0, -1))          # +x, -x, +y, -y
HALO = 6                                                   # pixels around a part in its image of the interface


class _Part:
    """The vertices of the grid that one MPI rank owns, with one layer of ghost vertices around them (2D or 3D).

    An array of the part is ``[..., nx + 2, ny + 2(, nz + 2)]``: entry ``k`` along an axis is the global vertex
    ``start + k - 1`` (periodic), the owned vertices are :meth:`owned`. :meth:`exchange` fills the ghost layer with
    the values of the neighbouring ranks (on one rank: from the other side of the cell). Vertex ``(i, j)`` is the
    lower-left corner of pixel ``(i, j)``, so a pixel array has the same layout. Without a discretization the part
    is the whole grid on one process (:func:`adapt_grid`).

    ``X`` are the reference positions of the vertices, not wrapped into the cell: neighbours are always ``h`` apart.
    """

    def __init__(self, shape, h, discretization=None):
        self.global_shape = tuple(int(n) for n in shape)
        self.dim = len(self.global_shape)
        self.h = h
        self.discretization = discretization
        if discretization is None:
            self.start, self.shape, self.comm = (0,) * self.dim, self.global_shape, None
        else:
            self.start = tuple(int(s) for s in discretization.fft.subdomain_locations)
            self.shape = tuple(int(n) for n in discretization.fft.nb_subdomain_grid_pts)
            communicator = discretization.communicator
            self.comm = communicator.mpi4py_comm if communicator.size > 1 else None
        axes = [np.arange(-1, n + 1) + s for n, s in zip(self.shape, self.start)]
        self.index = np.array(np.meshgrid(*axes, indexing='ij'))                # global index, not wrapped
        self.wrapped_index = np.mod(self.index, np.reshape(self.global_shape, (self.dim,) + (1,) * self.dim))
        self.X = self.index * h
        self._halo_fields = {}

    def owned(self, a):
        """The owned entries of an array of the part (a view)."""
        return a[(Ellipsis,) + (slice(1, -1),) * self.dim]

    def near(self, a, *offset):
        """The values of the vertex ``i + offset`` for every owned vertex ``i`` (a view of the owned size)."""
        return a[(Ellipsis,) + tuple(slice(1 + o, 1 + o + n) for o, n in zip(offset, self.shape))]

    def ring(self, a, *corner):
        """The values at the corner ``corner`` (0 or 1 per axis) of the elements whose lower-left vertex is owned or in
        the lower ghost layer, ``[..., nx + 1, ny + 1]``; element ``e`` of the ring has the lower-left vertex ``e``
        of the part, so the elements of the owned pixels are ``[..., 1:, 1:]``."""
        return a[(Ellipsis,) + tuple(slice(c, c + n + 1) for c, n in zip(corner, self.shape))]

    def ghosted(self, owned, dtype=None):
        """An array of the part with the owned entries ``owned`` and the ghost layer filled."""
        owned = np.asarray(owned)
        a = np.zeros(owned.shape[:owned.ndim - self.dim] + tuple(n + 2 for n in self.shape),
                     dtype=dtype or owned.dtype)
        self.owned(a)[...] = owned
        return self.exchange(a)

    def exchange(self, a):
        """Fill the ghost layer of ``a`` (in place) from the neighbouring ranks; returns ``a``."""
        if self.comm is None:                           # one process: the ghosts are the other side of the cell
            for axis in range(self.dim):
                k = a.ndim - self.dim + axis
                n = self.shape[axis]
                for ghost, source in ((0, n), (n + 1, 1)):
                    to, frm = [slice(None)] * a.ndim, [slice(None)] * a.ndim
                    to[k], frm[k] = ghost, source
                    a[tuple(to)] = a[tuple(frm)]
            return a
        disc = self.discretization
        components = a.shape[:a.ndim - self.dim]
        if components not in self._halo_fields:          # one muGrid field (with ghost layers) per shape
            name = 'grid_adaptation_halo_' + '_'.join(map(str, components or (1,)))
            self._halo_fields[components] = disc.field_collection.real_field(
                name=name, components=components or (1,), sub_pt='pixel')
        field = self._halo_fields[components]
        xp = tensor_operations.get_array_module(field.s)
        field.s[...] = xp.asarray(np.reshape(self.owned(a), field.s.shape).astype(float))
        disc.fft.communicate_ghosts(field)
        left = field._cpp.collection.nb_ghosts_left
        window = (Ellipsis,) + tuple(slice(g - 1, g + n + 1) for g, n in zip(left, self.shape))
        a[...] = np.reshape(tensor_operations.to_host(field.sg)[window], a.shape).astype(a.dtype)
        return a

    # reductions over all ranks
    def _reduce(self, value, operation):
        return value if self.comm is None else self.comm.allreduce(value, op=operation)

    def any(self, mask):
        return self._reduce(bool(np.any(mask)), MPI.LOR)

    def sum(self, value):
        return self._reduce(np.sum(value).item(), MPI.SUM)

    def max(self, value, empty=-np.inf):
        return self._reduce(float(np.max(value)) if np.size(value) else empty, MPI.MAX)

    def min(self, value, empty=np.inf):
        return self._reduce(float(np.min(value)) if np.size(value) else empty, MPI.MIN)

    def allgather(self, value):
        return [value] if self.comm is None else self.comm.allgather(value)

    def first_of(self, key):
        """The smallest ``key`` (a tuple) over all ranks."""
        return self._reduce(key, MPI.MIN)

    def flat_index(self, owned_mask_index):
        """The global flat index (row-major over the whole grid) of owned vertices given by local indices."""
        index = [self.owned(self.wrapped_index[axis])[owned_mask_index] for axis in range(self.dim)]
        return np.ravel_multi_index(index, self.global_shape)


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def _indicator(geometry, points, geometry_parameters, cell=(1.0, 1.0)):
    """Phase (0 / 1) at points [dim, ...] of the cell (periodic): the geometry is evaluated on the unit cell
    ``[0, 1)^dim``, stretched to the cell."""
    size = np.reshape(np.asarray(cell, dtype=float), (len(cell),) + (1,) * (np.ndim(points) - 1))
    points = np.mod(points, size) / size
    if callable(geometry):
        return np.asarray(geometry(points), dtype=float)
    return geometry_library.get(geometry, points, **geometry_parameters)


class _Interface:
    """Signed distance, normal and exact projection onto the interface of a geometry, from an image of the region
    ``[lower, upper)`` of the cell (coordinates not wrapped; the geometry is periodic).

    The image has ``fine`` pixels per unit length; its pixels are those of the image of the whole cell that lie in
    the region, so that every MPI rank samples the same points and the parts of the grid agree. The signed distance
    is exact within the region as far as the nearest interface point lies in it (a part takes its vertices plus a
    halo of ``HALO`` pixels); it is only used near the interface.
    """

    def __init__(self, geometry, geometry_parameters, fine, cell, lower, upper):
        self.geometry, self.parameters, self.fine, self.cell = geometry, geometry_parameters, fine, cell
        self.first = np.floor(np.asarray(lower, dtype=float) * fine + 1e-9).astype(int)   # global fine indices
        last = np.ceil(np.asarray(upper, dtype=float) * fine - 1e-9).astype(int)
        centres = [(np.arange(a, b) + 0.5) / fine for a, b in zip(self.first, last)]
        self.inside = _indicator(geometry, np.array(np.meshgrid(*centres, indexing='ij')), geometry_parameters,
                                 cell) > 0.5
        far = float(np.max(np.asarray(upper) - np.asarray(lower)))
        if self.inside.all() or not self.inside.any():                  # no interface in the region
            self.sdf = np.full(self.inside.shape, far if self.inside.all() else -far)
        else:
            inside = ndimage.distance_transform_edt(self.inside)
            outside = ndimage.distance_transform_edt(~self.inside)
            self.sdf = np.where(self.inside, inside - 0.5, -(outside - 0.5)) / fine
        self.normal = np.array(np.gradient(self.sdf, 1.0 / fine))

    def _interpolate(self, image, points):
        """Bilinear interpolation of the image of pixel-centre values at points [2, ...] (clamped to the image). The
        weights come from the position in the image of the whole cell, so every rank computes the same values."""
        value = 0.0
        index, weight = [], []
        for axis in range(2):
            u = np.asarray(points[axis]) * self.fine - 0.5               # in pixels of the image of the whole cell
            i0 = np.floor(u)
            w = u - i0
            i0 = i0.astype(int) - self.first[axis]
            below, above = i0 < 0, i0 > image.shape[axis] - 2
            index.append(np.clip(i0, 0, image.shape[axis] - 2))
            weight.append(np.where(below, 0.0, np.where(above, 1.0, w)))
        for di in (0, 1):
            for dj in (0, 1):
                w = (weight[0] if di else 1 - weight[0]) * (weight[1] if dj else 1 - weight[1])
                value = value + w * image[index[0] + di, index[1] + dj]
        return value

    def phase(self, points):
        return _indicator(self.geometry, points, self.parameters, self.cell) > 0.5

    def distance(self, points):
        """The signed distance at points [2, ...] (interpolated)."""
        return self._interpolate(self.sdf, points)

    def normal_at(self, points):
        """The normal (gradient of the signed distance, not normalized) at points [2, ...]."""
        return np.array([self._interpolate(self.normal[k], points) for k in range(2)])

    def project(self, points, h):
        """Nearest interface points of points [2, k]: along the normal, refined by bisection."""
        if points.shape[1] == 0:
            return points.copy()
        s = self.distance(points)
        n = self.normal_at(points)
        n /= np.maximum(np.linalg.norm(n, axis=0), 1e-12)
        a, b = -s - 0.5 * h, -s + 0.5 * h                         # points + t n, t in [a, b]
        phase_a, phase_b = self.phase(points + a * n), self.phase(points + b * n)
        for _ in range(30):
            mid = 0.5 * (a + b)
            same = self.phase(points + mid * n) == phase_a
            a, b = np.where(same, mid, a), np.where(same, b, mid)
        found = phase_a != phase_b
        return np.where(found, points + 0.5 * (a + b) * n, points - s * n)

    def owned_fine_pixels(self, lower, upper):
        """Mask of the pixels of the image whose centres lie in the box [lower, upper) (the vertices of a part):
        the parts of all ranks split the image of the cell without overlap."""
        centres = [(np.arange(m) + a + 0.5) / self.fine for m, a in zip(self.inside.shape, self.first)]
        inside = [(c >= lo) & (c < up) for c, lo, up in zip(centres, lower, upper)]
        return inside[0][:, None] & inside[1][None, :]


def _interface_part(part, geometry, geometry_parameters, fine, cell):
    """The image of the interface around the part: its vertices plus a halo of ``HALO`` pixels."""
    lower = (np.asarray(part.start) - HALO) * part.h
    upper = (np.asarray(part.start) + np.asarray(part.shape) + HALO) * part.h
    return _Interface(geometry, geometry_parameters, fine, cell, lower, upper)


def _owned_box(part):
    return np.asarray(part.start) * part.h, (np.asarray(part.start) + np.asarray(part.shape)) * part.h


def _interface_corners(interface, h, corner_angle, lower, upper):
    """Sharp corners of the interface in the box [lower, upper) (not wrapped), as points [k, 2].

    At every vertex of the zero contour of the signed-distance image the turning angle between the contour a window
    ``h / 3`` before and after it; a corner is a local maximum above ``corner_angle``. Measured at the vertices of the
    contour (the crossings of the image edges), the corners do not depend on where a contour line starts, so the
    parts of all ranks find the same corners."""
    import contourpy
    coordinates = [(np.arange(m) + a + 0.5) / interface.fine for m, a in zip(interface.sdf.shape, interface.first)]
    lines = contourpy.contour_generator(coordinates[0], coordinates[1], interface.sdf.T).lines(0.0)
    window = h / 3.0
    corners = []
    for line in lines:
        length = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        total = length[-1]
        if total < 4 * window:
            continue
        closed = np.linalg.norm(line[0] - line[-1]) < 1e-9 * max(1.0, total)
        s = length[:-1] if closed else length                  # a closed line repeats its first vertex

        def along(t):
            t = np.mod(t, total) if closed else t
            return np.c_[np.interp(t, length, line[:, 0]), np.interp(t, length, line[:, 1])]

        before = along(s) - along(s - window)
        after = along(s + window) - along(s)
        cosine = np.sum(before * after, axis=1) / np.maximum(
            np.linalg.norm(before, axis=1) * np.linalg.norm(after, axis=1), 1e-300)
        turn = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
        if not closed:
            turn[(s < window) | (s > total - window)] = 0.0    # too close to an end of the line
        for m in np.nonzero(turn > corner_angle)[0]:
            gap = np.abs(s - s[m])
            if closed:
                gap = np.minimum(gap, total - gap)
            if turn[m] >= turn[gap <= window].max():          # local maximum
                corners.append(line[m])
    corners = np.array(corners).reshape(-1, 2)
    return corners[np.all((corners >= lower) & (corners < upper), axis=1)]


def _all_corners(part, interface, h, corner_angle, cell):
    """The corners of the whole interface, in the cell, in the same order on every rank: every rank finds those in
    its part, all are gathered and sorted; corners closer than h / 4 (equal turns next to each other) are one."""
    lower, upper = _owned_box(part)
    local = np.mod(_interface_corners(interface, h, corner_angle, lower, upper), cell)
    corners = np.concatenate(part.allgather(local)).reshape(-1, 2)
    size = np.asarray(cell, dtype=float)
    unique = []
    for c in corners[np.lexsort((corners[:, 1], corners[:, 0]))]:
        if all(np.linalg.norm(np.mod(c - u + 0.5 * size, size) - 0.5 * size) > h / 4 for u in unique):
            unique.append(c)
    return np.array(unique).reshape(-1, 2)


# ---------------------------------------------------------------------------
# Element geometry (on a part: the elements of its ring, see _Part.ring)
# ---------------------------------------------------------------------------
def _element_corners(d_g, part):
    """Corner positions p00, p10, p01, p11 [2, nx + 1, ny + 1] of the elements of the ring of the grid X + d_g."""
    x = part.X + d_g
    return part.ring(x, 0, 0), part.ring(x, 1, 0), part.ring(x, 0, 1), part.ring(x, 1, 1)


def _bilinear(corners, a, b):
    """Position and Jacobian of the bilinear map at the local coordinates (a, b) in [0, 1]^2."""
    p00, p10, p01, p11 = corners
    x = (1 - a) * (1 - b) * p00 + a * (1 - b) * p10 + (1 - a) * b * p01 + a * b * p11
    dx_da = (1 - b) * (p10 - p00) + b * (p11 - p01)
    dx_db = (1 - a) * (p01 - p00) + a * (p11 - p10)
    return x, dx_da[0] * dx_db[1] - dx_da[1] * dx_db[0]


def _jacobians(d_g, part):
    """(J / h^2 at the 4 Gauss points, J / h^2 at the 4 corners) of the elements of the ring."""
    corners = _element_corners(d_g, part)
    gauss = np.array([_bilinear(corners, a, b)[1] for a in (GAUSS, 1 - GAUSS) for b in (GAUSS, 1 - GAUSS)])
    corner = np.array([_bilinear(corners, a, b)[1] for a in (0.0, 1.0) for b in (0.0, 1.0)])
    return gauss / part.h ** 2, corner / part.h ** 2


def _phase_fractions(d_g, part, interface, samples=8):
    """Area of every owned element and the fraction of it in phase 1 (samples^2 points of the bilinear map)."""
    corners = [c[:, 1:, 1:] for c in _element_corners(d_g, part)]
    t = (np.arange(samples) + 0.5) / samples
    area, phase_area = 0.0, 0.0
    for a in t:
        for b in t:
            x, jac = _bilinear(corners, a, b)
            area = area + jac
            phase_area = phase_area + jac * interface.phase(x)
    return area / samples ** 2, phase_area / np.where(area != 0, area, 1.0)


def _invalid_elements(d_g, part, min_jacobian, min_corner_jacobian=None):
    """Elements of the ring with J / h^2 < min_jacobian at a Gauss point (the only requirement of the pull-back);
    optionally also J / h^2 < min_corner_jacobian at a corner (None: corners not checked, so slightly non-convex
    elements are allowed)."""
    gauss, corner = _jacobians(d_g, part)
    bad = gauss.min(axis=0) < min_jacobian
    if min_corner_jacobian is not None:
        bad |= corner.min(axis=0) < min_corner_jacobian
    return bad


def _element_to_node(mask):
    """Owned vertices touching at least one element of the element mask of the ring [nx + 1, ny + 1]."""
    return mask[:-1, :-1] | mask[1:, :-1] | mask[:-1, 1:] | mask[1:, 1:]


def _keep_valid(new, old, part, min_jacobian, min_corner_jacobian=None):
    """new, with the vertices around invalid elements reset to old, widened until all elements are valid (old must be
    valid, so this ends at the latest with old); returns (grid, reset vertices)."""
    reset = np.zeros(part.shape, dtype=bool)
    grid = new
    for _ in range(int(np.prod(part.global_shape))):
        bad = _invalid_elements(grid, part, min_jacobian, min_corner_jacobian)
        if not part.any(bad):
            break
        reset |= _element_to_node(bad)
        grid = new.copy()
        part.owned(grid)[:, reset] = part.owned(old)[:, reset]
        part.exchange(grid)
    return grid, reset


# ---------------------------------------------------------------------------
# Springs and distances
# ---------------------------------------------------------------------------
def _relax_interior(d_g, kept, part, iterations, stiffness=None, constrain=None):
    """Weighted Laplace of the node displacement (Jacobi): every free vertex moves to the weighted mean of the
    displacements of its four neighbours, the vertices in ``kept`` stay; ``constrain(d_g)`` after every sweep (fixed
    components of vertices, e.g. on the faces of a body).

    The springs act on the displacement, ``sum_k w_k (d_k - d) = 0``, so the regular grid (``d = 0``) is the
    equilibrium and the weights only decide how far the moves of the boundary spread. Springs on the positions
    (``sum_k w_k (x_k - x) = 0``, rest length 0) would pull the whole grid towards the stiff springs at the interface
    when the weights vary; then the interface vertices cannot reach the interface without invalid elements."""
    d_g = d_g.copy()
    weights = [np.ones(part.shape) if stiffness is None else part.near(stiffness, *offset) for offset in NEIGHBOURS]
    total = sum(weights)
    free = ~part.owned(kept)
    for _ in range(iterations):
        update = sum(w * (part.near(d_g, *offset) - part.owned(d_g)) for w, offset in zip(weights, NEIGHBOURS))
        part.owned(d_g)[:, free] += (update / total)[:, free]
        if constrain is not None:
            d_g = constrain(d_g)
        part.exchange(d_g)
    return d_g


def _graph_distance(mask, part):
    """L1 (grid-graph) distance of every vertex to the vertices in mask (a ghosted array), periodic (by dilation)."""
    distance = np.where(mask, 0, -1)
    front, level = mask.copy(), 0
    while part.any(part.owned(distance) < 0) and part.any(part.owned(front)):
        level += 1
        grown = np.zeros(part.shape, dtype=bool)
        for offset in NEIGHBOURS:
            grown |= part.near(front, *offset)
        part.owned(front)[...] = grown & (part.owned(distance) < 0)
        part.owned(distance)[part.owned(front)] = level
        part.exchange(front)
        part.exchange(distance)
    return np.where(distance < 0, level + 1, distance)


def _assign_corners(corners, candidates, part, max_distance, cell):
    """The nearest candidate vertex of every corner (each vertex once; the same order and decision on every rank):
    (mask, target positions) of the owned vertices."""
    X = part.owned(part.X)
    is_corner = np.zeros(part.shape, dtype=bool)
    target = X.copy()
    size = np.reshape(np.asarray(cell, dtype=float), (2, 1, 1))
    for c in corners:
        offset = np.mod(c[:, None, None] - X + 0.5 * size, size) - 0.5 * size     # minimum image
        distance = np.where(candidates & ~is_corner, np.linalg.norm(offset, axis=0), np.inf)
        local = np.unravel_index(np.argmin(distance), distance.shape) if distance.size else None
        mine = (float(distance[local]), int(part.flat_index(local))) if local is not None else (np.inf, -1)
        best = part.first_of(mine)                            # nearest, then the first in the whole grid
        if best[0] < max_distance and best == mine:
            is_corner[local] = True
            target[:, local[0], local[1]] = X[:, local[0], local[1]] + offset[:, local[0], local[1]]
    return is_corner, target


def _clean_pixel_phase(v, part):
    """Flip pixels with 3 or 4 of their 4 neighbours in the other phase (single-pixel features would collapse when
    the staircase is mapped onto the interface); v is a ghosted pixel array."""
    v = v.copy()
    for _ in range(int(np.prod(part.global_shape))):
        other = sum((part.near(v, *offset) != part.owned(v)).astype(int) for offset in NEIGHBOURS)
        flip = other >= 3
        if not part.any(flip):
            break
        part.owned(v)[flip] = ~part.owned(v)[flip]
        part.exchange(v)
    return v


def _constraint(fixed_components):
    """(constrain(d_g), frozen vertices) from the ghosted components that must stay 0 (None: no constraint)."""
    if fixed_components is None:
        return None, None
    return (lambda d_g: np.where(fixed_components, 0.0, d_g)), fixed_components.all(axis=0)


# ---------------------------------------------------------------------------
# Methods (on a part; every rank runs them on its own part)
# ---------------------------------------------------------------------------
def _zecevic(part, interface, corners, cell, relaxation=0.3, tolerance=1e-6, min_iterations=200, max_iterations=3000,
             stiffness_b=0.5, stiffness_a=1.0, interior_sweeps=10, final_interior_iterations=500, min_jacobian=0.01,
             min_corner_jacobian=None, corner_distance=1.5, fixed_components=None):
    h = part.h
    constrain, frozen = _constraint(fixed_components)
    frozen_owned = None if frozen is None else part.owned(frozen)
    X, X_owned = part.X, part.owned(part.X)
    v = _clean_pixel_phase(part.exchange(interface.phase(X + 0.5 * h)), part)    # pixel phase on the regular grid
    phase = part.owned(v).astype(float)
    # boundary edges of vertex (i, j): +x edge between the pixels (i, j - 1), (i, j); -x: (i - 1, j - 1), (i - 1, j);
    # +y: (i - 1, j), (i, j); -y: (i - 1, j - 1), (i, j - 1)
    links = np.array([part.near(v, 0, 0) != part.near(v, 0, -1), part.near(v, -1, 0) != part.near(v, -1, -1),
                      part.near(v, 0, 0) != part.near(v, -1, 0), part.near(v, 0, -1) != part.near(v, -1, -1)])
    degree = links.sum(axis=0)
    boundary = degree > 0
    candidates = boundary & (degree == 2)
    if frozen is not None:
        candidates &= ~frozen_owned
    is_corner, corner_target = _assign_corners(corners, candidates, part, corner_distance * h, cell)
    junction = (degree > 2) & ~is_corner                            # pixels touching at a corner
    if frozen is not None:
        junction &= ~frozen_owned
    junction_target = X_owned.copy()
    junction_target[:, junction] = interface.project(X_owned[:, junction], h)
    target_fixed = np.where(is_corner, corner_target, junction_target)
    fixed_vertices = is_corner | junction
    chain = boundary & ~fixed_vertices
    if frozen is not None:
        chain &= ~frozen_owned
    boundary_ghosted = part.ghosted(boundary)
    kept = boundary_ghosted if frozen is None else boundary_ghosted | frozen   # not moved by the interior springs
    distance = _graph_distance(boundary_ghosted, part)
    stiffness = 1.0 / (distance + stiffness_a) ** stiffness_b
    d_g = np.zeros((2,) + X.shape[1:])
    step_h = [np.reshape(h * np.array(offset, dtype=float), (2, 1, 1)) for offset in NEIGHBOURS]
    # 2. boundary vertices move step by step (springs along the chains + projection), the corners and junctions
    # towards their targets, the interior relaxes in between; a move that makes an element invalid is undone
    for iteration in range(max_iterations):
        old = d_g.copy()
        d_owned = part.owned(d_g)
        offsets = [step + part.near(d_g, *offset) - d_owned for step, offset in zip(step_h, NEIGHBOURS)]
        chain_mean = sum(links[k] * offsets[k] for k in range(4)) / np.maximum(degree, 1)
        moved = X_owned + d_owned + relaxation * chain_mean
        s = interface.distance(moved)
        normal = interface.normal_at(moved)
        normal /= np.maximum(np.linalg.norm(normal, axis=0), 1e-12)
        # projection with a step limited to relaxation * h, so that the vertices come in gradually
        step = np.clip(-s, -relaxation * h, relaxation * h) * normal
        new = np.where(chain, moved + step - X_owned, d_owned)
        towards = target_fixed - X_owned - new
        length = np.linalg.norm(towards, axis=0)
        new = np.where(fixed_vertices, new + np.minimum(length, relaxation * h) * towards / np.maximum(length, 1e-30),
                       new)
        part.owned(d_g)[...] = new
        if constrain is not None:
            d_g = constrain(d_g)
        part.exchange(d_g)
        d_g = _relax_interior(d_g, kept, part, interior_sweeps, stiffness, constrain)
        d_g, _ = _keep_valid(d_g, old, part, min_jacobian, min_corner_jacobian)
        moves = np.linalg.norm(part.owned(d_g - old)[:, boundary], axis=0)
        if part.max(moves, empty=0.0) / h < tolerance and iteration >= min_iterations:
            break
    # 3. exact projection of the chain vertices (small correction) and final interior relaxation
    exact = d_g.copy()
    x_chain = X_owned[:, chain] + part.owned(d_g)[:, chain]
    part.owned(exact)[:, chain] = interface.project(x_chain, h) - X_owned[:, chain]
    if constrain is not None:
        exact = constrain(exact)
    part.exchange(exact)
    exact = _relax_interior(exact, kept, part, final_interior_iterations, stiffness, constrain)
    d_g, _ = _keep_valid(exact, d_g, part, min_jacobian, min_corner_jacobian)
    x = X_owned + part.owned(d_g)
    on = np.linalg.norm(interface.project(x[:, boundary], h) - x[:, boundary], axis=0) < 1e-3 * h
    return d_g, phase, {'nb_boundary_nodes': part.sum(boundary), 'nb_on_interface': part.sum(on),
                        'nb_corner_nodes': part.sum(is_corner), 'nb_junctions': part.sum(junction),
                        'boundary_iterations': iteration + 1}


def _snap(part, interface, corners, cell, smoothing_iterations=300, min_jacobian=0.05, corner_distance=0.75,
          fixed_components=None):
    h = part.h
    constrain, frozen = _constraint(fixed_components)
    frozen_owned = np.zeros(part.shape, dtype=bool) if frozen is None else part.owned(frozen)
    X, X_owned = part.X, part.owned(part.X)
    is_corner, target = _assign_corners(corners, ~frozen_owned, part, corner_distance * h, cell)
    # every grid edge crossed by the interface moves its end vertex closer to the crossing onto it; a vertex takes
    # the closest crossing of its four edges (on ties the first edge in the order of the whole grid: x edges, then
    # y edges, each by its first vertex)
    phase_vertex = interface.phase(X)
    best = np.full(part.shape, np.inf)

    def crossing(start, phase_start, unit):
        """t in (0, 1) of the crossing on the edges from start along unit (bisection)."""
        a, b = np.zeros(start.shape[1]), np.ones(start.shape[1])
        for _ in range(30):
            mid = 0.5 * (a + b)
            same = interface.phase(start + mid * unit[:, None]) == phase_start
            a, b = np.where(same, mid, a), np.where(same, b, mid)
        return 0.5 * (a + b)

    def offer(mask, t, end):
        """Vertices in mask get the crossing at t of their edge if it is closer (end: the vertex is at t = 1)."""
        distance = np.where(mask, (1 - t if end else t) * h, np.inf)
        better = (distance < best) & ~is_corner & ~frozen_owned
        best[better] = distance[better]
        for k in range(2):
            target[k][better] = X_owned[k][better] + (t[better] - 1 if end else t[better]) * unit[k]

    for axis in (0, 1):
        unit = np.zeros(2)
        unit[axis] = h
        minus = tuple(-1 if k == axis else 0 for k in range(2))
        plus = tuple(1 if k == axis else 0 for k in range(2))
        t_lower, t_upper = np.full(part.shape, 0.5), np.full(part.shape, 0.5)
        lower = part.near(phase_vertex, *minus) != part.owned(phase_vertex)     # the edge from i - 1 to i
        upper = part.owned(phase_vertex) != part.near(phase_vertex, *plus)      # the edge from i to i + 1
        start = part.near(X, *minus)
        t_lower[lower] = crossing(start[:, lower], part.near(phase_vertex, *minus)[lower], unit)
        t_upper[upper] = crossing(X_owned[:, upper], part.owned(phase_vertex)[upper], unit)
        first = part.owned(part.wrapped_index[axis]) == 0      # the lower edge of vertex 0 is the last edge
        offer(lower & (t_lower > 0.5) & ~first, t_lower, end=True)
        offer(upper & (t_upper <= 0.5), t_upper, end=False)
        offer(lower & (t_lower > 0.5) & first, t_lower, end=True)
    snapped = is_corner | np.isfinite(best)
    target_ghosted = X.copy()
    part.owned(target_ghosted)[...] = target
    if constrain is not None:
        target_ghosted = X + constrain(target_ghosted - X)          # on a face: only along it
    target = part.owned(target_ghosted)
    released = 0
    while True:
        kept = part.ghosted(snapped | frozen_owned)
        d_g = part.ghosted(np.where(snapped, target - X_owned, 0.0))
        d_g = _relax_interior(d_g, kept, part, smoothing_iterations, constrain=constrain)
        bad = _invalid_elements(d_g, part, min_jacobian)
        if not part.any(bad):
            break
        vertices = _element_to_node(bad) & snapped
        if not part.any(vertices):
            break
        # release the snapped vertex with the largest move (the first in the whole grid on ties)
        move = np.where(vertices, np.linalg.norm(target - X_owned, axis=0), -1.0)
        local = np.unravel_index(np.argmax(move), move.shape)
        mine = (-float(move[local]), int(part.flat_index(local)))
        if part.first_of(mine) == mine:
            snapped[local] = False
        released += 1
    _, fraction = _phase_fractions(d_g, part, interface)
    info = {'nb_corner_nodes': part.sum(is_corner), 'nb_snapped': part.sum(snapped), 'nb_released': released}
    return d_g, (fraction > 0.5).astype(float), info


METHODS = {'zecevic': _zecevic, 'snap': _snap}


def _quality(part, d_g, phase, interface, samples=8):
    """grid_quality of the grid of all parts (every rank its own part, global values)."""
    area, fraction = _phase_fractions(d_g, part, interface, samples)
    wrong = np.where(phase > 0.5, 1.0 - fraction, fraction)
    gauss, corner = _jacobians(d_g, part)
    lower, upper = _owned_box(part)
    owned_pixels = interface.owned_fine_pixels(lower, upper)
    return {'solid_fraction': part.sum(area * (phase > 0.5)),
            'exact_fraction': part.sum(interface.inside[owned_pixels]) / part.sum(owned_pixels),
            'misassigned_area': part.sum(area * wrong), 'nb_cut': int(part.sum(wrong > 0.02)),
            'min_gauss_J': part.min(gauss[:, 1:, 1:]), 'min_corner_J': part.min(corner[:, 1:, 1:]),
            'max_move': part.max(np.abs(part.owned(d_g))) / part.h}


def _adapt_part(part, interface, cell, method, corner_angle, fixed_components, options):
    """Run a method on every part: the ghosted grid displacement, the phase of the owned pixels and the info."""
    corners = _all_corners(part, interface, part.h, corner_angle, cell)
    d_g, phase, info = METHODS[method](part, interface, corners, cell, fixed_components=fixed_components, **options)
    min_gauss = part.min(_jacobians(d_g, part)[0][:, 1:, 1:])
    if not min_gauss > 0.0:
        raise RuntimeError(f'{method} grid {part.global_shape[0]} x {part.global_shape[1]} is not valid: min J / h^2 '
                           f'at the Gauss points {min_gauss:.3g}')
    info.update(_quality(part, d_g, phase, interface))
    info.update(method=method, nb_corners_found=len(corners), corners=corners)
    return d_g, phase, info


def _print_info(info, shape):
    print(f"{info['method']} grid {shape[0]} x {shape[1]}: " + ', '.join(
        f'{key} {value:.4g}' if isinstance(value, float) else f'{key} {value}' for key, value in info.items()
        if key not in ('corners', 'method')))


def _unit_cell(shape, cell=None, fine=None):
    """(cell, h, fine) of a grid of ``shape`` pixels: the cell ``shape / max(shape)`` (square pixels, the longest
    side 1; the unit cell for a square grid) unless given, its pixel size and the pixels per unit length of the
    signed-distance image (default ``max(512, 8 max(shape))``)."""
    shape = np.asarray(shape)
    cell = tuple(shape / shape.max()) if cell is None else tuple(float(c) for c in cell)
    h = cell[0] / shape[0]
    if not np.isclose(cell[1] / shape[1], h, rtol=1e-12):
        raise ValueError(f'grid_adaptation: the pixels of the cell {cell} with {tuple(shape)} pixels are not square')
    return cell, h, (fine or max(512, 8 * int(shape.max()))) / max(cell)


def adapt_grid(nb_pixels, geometry, method='zecevic', geometry_parameters=None, fine=None, corner_angle=35.0,
               verbose=True, cell=None, fixed_components=None, **options):
    """Conformal grid for a two-phase geometry, the whole grid on one process (for a discretization, also under MPI:
    :func:`zecevic`, :func:`snap`).

    Parameters
    ----------
    nb_pixels : int or (int, int)
        Grid size, ``nx x ny`` pixels (square pixels).
    geometry : str or callable
        Name from :func:`muFFTTO.geometry.available` or ``phase(points [2, ...]) -> 0 / 1``.
    method : str
        ``'zecevic'`` or ``'snap'`` (see the module docstring).
    geometry_parameters : dict, optional
        Passed to the geometry.
    fine : int, optional
        Resolution of the image for the signed distance and the corner detection, along the longest side
        (default ``max(512, 8 n)``).
    corner_angle : float
        Minimal turning angle (degrees) of the interface contour over ~h/3 for a corner.
    cell : (float, float), optional
        The cell, with square pixels; default ``nb_pixels / max(nb_pixels)`` (the unit cell for a square grid).
        The geometry is evaluated on the unit cell stretched to it; ``d_g`` is in its units.
    fixed_components : ndarray of bool [2, nx, ny], optional
        Components of the vertex displacement that stay 0: both for a vertex that must not move, the normal one for a
        vertex that may slide along a plane (e.g. on a face of a body).
    **options
        Method options (see ``_zecevic`` / ``_snap``).

    Returns
    -------
    d_g : ndarray [2, nx, ny]
        Vertex displacement of the grid.
    phase : ndarray [nx, ny]
        Phase (0 / 1) of every element.
    info : dict
        Method statistics and :func:`grid_quality`.
    """
    shape = tuple(int(k) for k in np.broadcast_to(np.atleast_1d(nb_pixels), (2,)))
    cell, h, fine = _unit_cell(shape, cell, fine)
    part = _Part(shape, h)
    interface = _interface_part(part, geometry, geometry_parameters or {}, fine, cell)
    fixed = None if fixed_components is None else np.asarray(fixed_components)[(slice(None), *part.wrapped_index)]
    d_g, phase, info = _adapt_part(part, interface, cell, method, corner_angle, fixed, options)
    if verbose:
        _print_info(info, shape)
    return part.owned(d_g).copy(), phase, info


# ---------------------------------------------------------------------------
# The methods for a discretization: vertex coordinates for grid.set_grid_deformation
# ---------------------------------------------------------------------------
def zecevic(discretization, geometry, geometry_parameters=None, boundary='sliding', grading=None, cache=None,
            **options):
    """Interface-fitted grid of Zecevic et al. (see the module docstring) for ``discretization``.

    Returns the vertex coordinates ``x [2, nx, ny]`` of the pixels of this MPI rank and their phase ``[nx, ny]``
    (0 / 1), the input of ``discretization.grid.set_grid_deformation(x, phase=phase)``. ``geometry`` (on the unit
    cell, stretched to the cell of the discretization), ``geometry_parameters`` and ``options`` as in
    :func:`adapt_grid`, e.g. ``min_jacobian``, ``verbose``.

    Every MPI rank computes its own part of the grid: its vertices, a layer of ghost vertices exchanged with the
    neighbouring ranks after every step, and the image of the interface around its part. What concerns the whole
    grid is decided together (which vertex goes to a corner, when the iterations stop), so the grid does not depend
    on the number of ranks.

    A body with faces (:class:`muFFTTO.domain.Domain`): the geometry is given on the body (its unit cell, stretched
    to the body), the void frame does not move, and the vertices of a face slide along it (``boundary='sliding'``,
    the face stays planar) or stay where they are (``'fixed'``).

    ``grading``: a dict ``{'focus': ..., 'strength': ...}`` as for :func:`graded`. The grid is then fitted to the
    interface *and* graded: the fit is done in the coordinates of the graded grid (on the geometry pulled back by the
    graded map), and the fitted grid is graded, ``x = graded map(X + d_fit)``. The vertices of the fit stay on the
    interface, because the graded map maps the pulled-back interface onto the interface.

    ``cache``: a folder. The grid is stored there (NetCDF, every rank its part) and read again by a later call with
    the same parameters (the method, the grid, the cell, ``boundary``, ``grading``, the options and the geometry
    sampled on the image of the interface), also with another number of ranks.
    """
    return _vertex_coordinates(discretization, geometry, 'zecevic', geometry_parameters, options, boundary, grading,
                               cache)


def snap(discretization, geometry, geometry_parameters=None, boundary='sliding', grading=None, cache=None, **options):
    """Vertices snapped onto the interface (see the module docstring) for ``discretization``; returns ``x, phase`` of
    the pixels of this MPI rank and treats MPI, a body with faces, ``grading`` and ``cache`` as :func:`zecevic`."""
    return _vertex_coordinates(discretization, geometry, 'snap', geometry_parameters, options, boundary, grading, cache)


# ---------------------------------------------------------------------------
# Graded grids: nodes clustered towards a point, a line or a plane (2D and 3D)
# ---------------------------------------------------------------------------
def graded_axis(s, focus, strength, periodic=True):
    """The grading of one axis: the reference coordinate ``s`` -> the graded coordinate ``g(s)``, both fractions of
    the axis. The focus stays where it is, ``g(focus) = focus``, and the spacing of the graded nodes, ``h g'(s)``,
    is ``(1 - strength) h`` there and grows smoothly to ``(1 + strength) h`` farthest from it.

    A periodic axis: ``g'(s) = 1 - strength cos(2 pi (s - focus))``, whose mean is 1, so ::

        g(s) = s - strength / (2 pi) sin(2 pi (s - focus)),        g(s + 1) = g(s) + 1,

    coarsest half a period from the focus (the whole grid may shift, ``x - X`` stays periodic).

    An axis with faces (``g(0) = 0``, ``g(1) = 1``: the faces stay): a half cosine on either side of the focus,
    coarsest at the faces, ::

        g(s) = s + strength c / pi sin(pi s / c)                     for s <= c = focus,
        g(s) = s - strength (1 - c) / pi sin(pi (s - c) / (1 - c))   for s >= c;

    ``g'`` and ``g''`` are continuous at the focus. A focus on a face (0 or 1) refines only that face, and the focus
    1/2 gives the periodic formula.

    ``g' >= 1 - strength > 0``: the map is monotone, the graded grid valid.
    """
    if periodic:
        return s - strength / (2 * np.pi) * np.sin(2 * np.pi * (s - focus))
    c = focus
    below = s + strength * c / np.pi * np.sin(np.pi * s / c) if c > 0 else s
    above = s - strength * (1 - c) / np.pi * np.sin(np.pi * (s - c) / (1 - c)) if c < 1 else s
    return np.where(s <= c, below, above)


def _graded_cell_map(discretization, focus, strength=0.5):
    """The graded map on the fractions ``t`` of the whole cell (points ``[dim, ...]`` -> points): every axis with a
    focus graded by :func:`graded_axis` within the body; the faces and the void frame beyond them stay."""
    disc = discretization
    dim = disc.domain_dimension
    if len(focus) != dim:
        raise ValueError(f'graded: focus needs one entry per axis (a fraction of the body or None), got {focus}')
    strength = np.broadcast_to(np.asarray(strength, dtype=float), (dim,))
    for axis in range(dim):
        if focus[axis] is not None and not (0 <= focus[axis] <= 1 and 0 <= strength[axis] < 1):
            raise ValueError(f'graded: focus must be in [0, 1] (a fraction of the body) and strength in [0, 1), got '
                             f'focus {focus}, strength {tuple(strength)}')
    nb = np.asarray(disc.nb_of_pixels_global, dtype=float)
    lower = np.asarray(disc.body_pixel_offset) / nb                    # the body, in fractions of the cell
    length = np.asarray(disc.nb_body_pixels) / nb

    def grade(t):
        graded_t = np.array(t, dtype=float, copy=True)
        for axis in range(dim):
            if focus[axis] is None:
                continue
            periodic = axis in disc.domain.periodic_axes
            s = (t[axis] - lower[axis]) / length[axis]                  # 0 at the lower face, 1 at the upper face
            g = lower[axis] + length[axis] * graded_axis(s, focus[axis], strength[axis], periodic)
            graded_t[axis] = g if periodic else np.where((s > 0) & (s < 1), g, t[axis])
        return graded_t

    return grade


def graded(discretization, focus, strength=0.5):
    """A grid graded towards a point, a line or a plane: the vertex coordinates ``x [dim, nx, ny(, nz)]`` of the pixels
    of this MPI rank, for ``discretization.grid.set_grid_deformation(x)`` (2D and 3D).

    Every axis with a focus is graded on its own (:func:`graded_axis`; a separable map, so grid lines, faces and
    planes of nodes stay planar): the spacing is ``(1 - strength) h`` at the focus and grows smoothly to
    ``(1 + strength) h`` farthest from it, the number of nodes stays the same.

    Parameters
    ----------
    discretization : Discretization
        With ``grid='adapted'``.
    focus : sequence, one entry per axis
        The fraction of the body (of the cell for a periodic cell) where the nodes cluster, 0 at its lower face and
        1 at its upper face, or None for an axis that stays regular. E.g. ``(0.5, None)``: towards the line
        x = L_x / 2; ``(0.5, 1.0)``: towards the middle of the upper face.
    strength : float or sequence of float, in [0, 1)
        For all axes or one per axis.

    On a body with faces an axis is graded within the body only: the faces stay where they are (and planar), the
    void frame beyond a face moves only along it, with the grid lines through the body. The phase of a pixel is the
    material at its centre on the graded grid (:func:`pixel_phase`). Every MPI rank computes its own vertices.
    """
    disc = discretization
    dim = disc.domain_dimension
    shape = (dim,) + (1,) * dim
    index = np.asarray(tensor_operations.to_host(disc.fft.icoords), dtype=float)      # global index of the vertices
    t = index / np.reshape(disc.nb_of_pixels_global, shape)
    return _graded_cell_map(disc, focus, strength)(t) * np.reshape(np.asarray(disc.domain_size, dtype=float), shape)


def pixel_phase(discretization, geometry, x=None, geometry_parameters=None):
    """The phase (0 / 1) of every pixel of this MPI rank: the geometry at the centre of the pixel (the mean of its
    corners), ``[nx, ny(, nz)]``.

    The grid is given by ``x``, the vertex coordinates of the local pixels as an adaptation method returns them
    (e.g. :func:`graded`), or else it is the current grid of the discretization (regular, or after
    ``set_grid_deformation``). The corners on the upper side of the local pixels come from the neighbouring rank.

    ``geometry`` and ``geometry_parameters`` as for :func:`zecevic`: a name from :func:`muFFTTO.geometry.available`
    or a callable ``phase(points)``, on the unit cell stretched to the cell (to the body for a body with faces; the
    void frame gets the phase of the nearest body point)."""
    disc = discretization
    dim = disc.domain_dimension
    shape = (dim,) + (1,) * dim

    def column(values):
        return np.reshape(np.asarray(values, dtype=float), shape)

    part = _Part(disc.nb_of_pixels_global, 1.0, disc)
    X = part.owned(part.index) * column(disc.pixel_size)               # the vertices of the local pixels
    if x is not None:
        displacement = np.asarray(tensor_operations.to_host(x), dtype=float) - X
    elif disc.grid.is_adapted:
        displacement = tensor_operations.to_host(disc.grid.displacement.s)[:, 0]
    else:
        displacement = np.zeros_like(X)
    displacement = part.ghosted(displacement)
    corners = [part.near(displacement, *corner) for corner in itertools.product((0, 1), repeat=dim)]
    centre = X + 0.5 * column(disc.pixel_size) + np.mean(corners, axis=0)
    t = np.mod(centre / column(disc.domain_size), 1.0)                                   # fractions of the cell
    s = np.clip((t * column(disc.nb_of_pixels_global) - column(disc.body_pixel_offset))
                / column(disc.nb_body_pixels), 0.0, np.nextafter(1.0, 0.0))             # fractions of the body
    if callable(geometry):
        return (np.asarray(geometry(s), dtype=float) > 0.5).astype(float)
    return (geometry_library.get(geometry, s, **(geometry_parameters or {})) > 0.5).astype(float)


def gather(discretization, local):
    """The whole array ``[..., Nx, Ny(, Nz)]`` on MPI rank 0 (None on the other ranks) from the parts
    ``[..., nx, ny(, nz)]`` of all ranks, e.g. ``x`` and ``phase`` of an adaptation method: for plots and files,
    not for computing."""
    disc = discretization
    dim = disc.domain_dimension
    local = np.asarray(tensor_operations.to_host(local))
    if disc.communicator.size == 1:
        return local.copy()
    start = tuple(int(k) for k in disc.fft.subdomain_locations)
    pieces = disc.communicator.mpi4py_comm.gather((start, local), root=0)
    if pieces is None:
        return None
    whole = np.empty(local.shape[:local.ndim - dim] + tuple(disc.nb_of_pixels_global), dtype=local.dtype)
    for begin, piece in pieces:
        whole[(Ellipsis,) + tuple(slice(b, b + n) for b, n in zip(begin, piece.shape[piece.ndim - dim:]))] = piece
    return whole


# ---------------------------------------------------------------------------
# Geometry from an image (a micrograph, a CT slice, a segmentation)
# ---------------------------------------------------------------------------
def otsu_threshold(image, nb_bins=256):
    """Otsu's threshold of a grayscale image: the gray value ``t`` that splits the pixels into the two classes
    below and above it with the largest between-class variance ::

        sigma_B^2(t) = w_0(t) w_1(t) (mu_0(t) - mu_1(t))^2

    (``w``: the fraction of pixels of a class, ``mu``: its mean gray value), equivalently the smallest variance
    within the classes. Computed on a histogram of ``nb_bins`` bins; if several splits are equally good (e.g. an
    image of two values), the middle of them."""
    values = np.asarray(image, dtype=float).ravel()
    counts, edges = np.histogram(values, bins=nb_bins)
    centres = 0.5 * (edges[1:] + edges[:-1])
    w_0 = np.cumsum(counts)                                # pixels in the bins 0..k (class 0) ...
    w_1 = values.size - w_0                                # ... and above
    sum_0 = np.cumsum(counts * centres)
    mu_0 = sum_0 / np.maximum(w_0, 1)
    mu_1 = (sum_0[-1] - sum_0) / np.maximum(w_1, 1)
    between = w_0 * w_1 * (mu_0 - mu_1) ** 2
    best = np.flatnonzero(between >= between.max() * (1 - 1e-12))
    return 0.5 * (edges[best[0] + 1] + edges[best[-1] + 1])     # the upper edge of bin k splits k and k + 1


def image_geometry(image, threshold=None, periodic=True):
    """A geometry from an image, ``phase(points)`` for :func:`zecevic`, :func:`snap`, :func:`pixel_phase` and
    :func:`adapt_grid`: phase 1 where the image is above ``threshold``, 0 below.

    Parameters
    ----------
    image : array [nx, ny]
        Gray values or a segmentation (e.g. 0 / 1). Pixel ``(i, j)`` is the i-th along x and the j-th along y (the
        layout of muFFTTO; an image file read with matplotlib, rows from the top, is ``image[::-1].T``). It covers the
        unit cell (the body for a body with faces). For phase 1 in the dark regions pass ``-image``.
    threshold : float, optional
        Default: Otsu's threshold (:func:`otsu_threshold`).
    periodic : bool
        The image wraps around (a periodic microstructure); else its outer pixels extend beyond it (a body).

    The image is interpolated bilinearly between its pixel centres, so the interface is the contour line of the
    image at the threshold: smoother than its pixel staircase, resolved to the pixels of the image, which should be
    finer than the grid.
    """
    image = np.asarray(image, dtype=float)
    if image.ndim != 2:
        raise ValueError(f'image_geometry: a 2D image [nx, ny] is needed, got the shape {image.shape}')
    threshold = otsu_threshold(image) if threshold is None else float(threshold)
    n = image.shape

    def index(i, axis):
        return i % n[axis] if periodic else np.clip(i, 0, n[axis] - 1)

    def phase(points):                                    # points [2, ...] in the unit cell
        u = [np.asarray(points[axis]) * n[axis] - 0.5 for axis in range(2)]   # in pixels, from the first centre
        i = [np.floor(u[axis]).astype(int) for axis in range(2)]
        a = [u[axis] - i[axis] for axis in range(2)]
        value = 0.0
        for di in (0, 1):
            for dj in (0, 1):
                weight = (a[0] if di else 1 - a[0]) * (a[1] if dj else 1 - a[1])
                value = value + weight * image[index(i[0] + di, 0), index(i[1] + dj, 1)]
        return (value > threshold).astype(float)

    phase.threshold = threshold
    return phase


# ---------------------------------------------------------------------------
# Shared by zecevic and snap
# ---------------------------------------------------------------------------
def _body_geometry_and_constraints(discretization, geometry, geometry_parameters, boundary):
    """For a body with faces: the geometry on the unit cell of the whole grid from the geometry on the body (outside
    the body the phase of its nearest point, so that the faces are not interfaces), and the function that gives the
    fixed components of vertices from their global index (frame: both; faces: the normal one, or both for
    ``boundary='fixed'``). A periodic cell: unchanged, no fixed components."""
    disc = discretization
    non_periodic = [axis for axis in range(2) if axis not in disc.domain.periodic_axes]
    if not non_periodic:
        return geometry, geometry_parameters, None
    if boundary not in ('sliding', 'fixed'):
        raise ValueError(f"boundary must be 'sliding' or 'fixed', got {boundary!r}")
    nb = np.reshape(np.asarray(disc.nb_of_pixels_global, dtype=float), (2, 1))
    offset = np.reshape(np.asarray(disc.body_pixel_offset, dtype=float), (2, 1))
    size = np.reshape(np.asarray(disc.nb_body_pixels, dtype=float), (2, 1))
    parameters = geometry_parameters or {}

    def on_body(points):                               # points [2, ...] in the unit cell of the whole grid
        flat = points.reshape(2, -1)
        body = np.clip((flat * nb - offset) / size, 0.0, np.nextafter(1.0, 0.0))
        return _indicator(geometry, body, parameters).reshape(points.shape[1:])

    def fixed_components(index):                       # index [2, ...]: global vertex index
        fixed = np.zeros((2,) + index.shape[1:], dtype=bool)
        for axis in non_periodic:
            lower = disc.body_pixel_offset[axis]
            upper = lower + disc.nb_body_pixels[axis]
            fixed[:, (index[axis] < lower) | (index[axis] > upper)] = True              # the void frame
            on_face = (index[axis] == lower) | (index[axis] == upper)
            if boundary == 'fixed':
                fixed[:, on_face] = True
            else:
                fixed[axis, on_face] = True                                              # slides along the face
        return fixed

    return on_body, None, fixed_components


def _mix(k):
    """A 64-bit hash of every integer of k (splitmix64)."""
    z = np.asarray(k, dtype=np.uint64) + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def _cache_file(cache, part, interface, discretization, method, boundary, grading, options):
    """The file of the grid in the folder ``cache``: named by a hash of the parameters and of the geometry sampled on
    the image of the interface, so that a callable geometry is recognized by what it is, not by its name. The parts
    of all ranks hash their pixels of the image together (XOR), so the name does not depend on the number of ranks."""
    lower, upper = _owned_box(part)
    phase_one = interface.owned_fine_pixels(lower, upper) & interface.inside
    i, j = np.nonzero(phase_one)
    flat = (i + interface.first[0]).astype(np.int64) * (1 << 31) + (j + interface.first[1])
    local = int(np.bitwise_xor.reduce(_mix(flat))) if flat.size else 0
    fingerprint = local if part.comm is None else part.comm.allreduce(local, op=MPI.BXOR)
    text = repr((method, part.global_shape, tuple(np.asarray(discretization.domain_size, dtype=float)),
                 discretization.body_pixel_offset, boundary, grading, interface.fine, part.sum(phase_one), fingerprint,
                 sorted((key, value) for key, value in options.items() if key != 'verbose')))
    key = hashlib.sha1(text.encode()).hexdigest()[:16]
    return os.path.join(cache, f'{method}_{part.global_shape[0]}x{part.global_shape[1]}_{key}.nc')


def _cache_fields(discretization):
    fc = discretization.field_collection
    return (fc.real_field(name='grid_adaptation_x', components=(2,), sub_pt='pixel'),
            fc.real_field(name='grid_adaptation_phase', components=(1,), sub_pt='pixel'))


def _vertex_coordinates(discretization, geometry, method, geometry_parameters, options, boundary='sliding',
                        grading=None, cache=None):
    disc = discretization
    if disc.domain_dimension != 2:
        raise NotImplementedError(f'grid_adaptation.{method}: 2D only')
    options = dict(options)
    verbose = options.pop('verbose', True)
    corner_angle = options.pop('corner_angle', 35.0)
    nb_pixels = tuple(disc.nb_of_pixels_global)
    cell, h, fine = _unit_cell(nb_pixels, None, options.pop('fine', None))
    part = _Part(nb_pixels, h, disc)
    geometry_on_cell, parameters, fixed_function = _body_geometry_and_constraints(disc, geometry,
                                                                                  geometry_parameters, boundary)
    grade = None
    if grading is not None:                            # fit in the graded coordinates: the geometry pulled back
        grade = _graded_cell_map(disc, **grading)
        physical_geometry, physical_parameters = geometry_on_cell, parameters or {}

        def geometry_on_cell(t):
            return _indicator(physical_geometry, grade(t), physical_parameters)

        parameters = None
    interface = _interface_part(part, geometry_on_cell, parameters or {}, fine, cell)
    if cache is not None:
        file = _cache_file(cache, part, interface, disc, method, boundary, grading, dict(options, fine=fine,
                                                                                         corner_angle=corner_angle))
        exists = os.path.exists(file) if part.comm is None else part.comm.bcast(
            os.path.exists(file) if part.comm.rank == 0 else None, root=0)
        x_field, phase_field = _cache_fields(disc)
        if exists:
            io_utils.load_fields(file, [x_field, phase_field], communicator=disc.communicator)
            return (np.array(tensor_operations.to_host(x_field.s))[:, 0],
                    np.array(tensor_operations.to_host(phase_field.s))[0, 0])
    fixed = None if fixed_function is None else fixed_function(part.wrapped_index)
    d_g, phase, info = _adapt_part(part, interface, cell, method, corner_angle, fixed, options)
    if verbose and disc.communicator.rank == 0:
        _print_info(info, nb_pixels)
    size = np.reshape(np.asarray(disc.domain_size, dtype=float), (2, 1, 1))
    if grade is None:                                  # x = X + d, d from the units of the cell to the domain
        X = part.owned(part.index) * np.reshape(np.asarray(disc.pixel_size, dtype=float), (2, 1, 1))
        x = X + part.owned(d_g) * size / np.reshape(cell, (2, 1, 1))
    else:                                              # x = graded map(X + d_fit), in fractions of the cell
        x = grade(part.owned(part.X + d_g) / np.reshape(cell, (2, 1, 1))) * size
    if cache is not None:
        if disc.communicator.rank == 0:
            os.makedirs(cache, exist_ok=True)
        disc.communicator.barrier()
        xp = tensor_operations.get_array_module(x_field.s)
        x_field.s[...] = xp.asarray(x[:, np.newaxis])
        phase_field.s[...] = xp.asarray(phase[np.newaxis, np.newaxis])
        io_utils.save_fields(file, [x_field, phase_field], communicator=disc.communicator)
    return x, phase


def grid_quality(d_g, phase, geometry, geometry_parameters=None, samples=8, cell=None):
    """Geometric quality of a grid with element phases (the whole grid, on one process).

    Returns a dict: ``solid_fraction`` (area of phase 1), ``exact_fraction``,
    ``misassigned_area`` (area of the elements in the wrong phase, by sampling the
    bilinear maps), ``nb_cut`` (elements with 2-98 % of the other phase),
    ``min_gauss_J`` / ``min_corner_J`` (J / h^2), ``max_move`` (max |d_g| / h).
    """
    cell, h, fine = _unit_cell(d_g.shape[1:], cell)
    part = _Part(d_g.shape[1:], h)
    interface = _interface_part(part, geometry, geometry_parameters or {}, fine, cell)
    return _quality(part, part.ghosted(d_g), phase, interface, samples)


def plot_grid(ax, d_g, phase, color_solid=(0.35, 0.35, 0.35), color_medium=(0.75, 0.87, 1.0), linewidth=0.2,
              cell=None, periodic_copies=False):
    """Draw the elements of the grid X + d_g coloured by phase (periodic corners added); ``cell`` as for
    :func:`adapt_grid`. ``periodic_copies``: also draw the periodic images of the grid next to it and show the cell
    only (for a grid whose vertices left the cell, e.g. a graded grid)."""
    from matplotlib.colors import ListedColormap
    nx, ny = d_g.shape[1:]
    cell, h, _ = _unit_cell((nx, ny), cell)
    i, j = np.meshgrid(np.arange(nx + 1), np.arange(ny + 1), indexing='ij')
    x = i * h + d_g[0][i % nx, j % ny]
    y = j * h + d_g[1][i % nx, j % ny]
    shifts = itertools.product((-1, 0, 1), repeat=2) if periodic_copies else [(0, 0)]
    for a, b in shifts:
        ax.pcolormesh(x + a * cell[0], y + b * cell[1], phase, cmap=ListedColormap([color_medium, color_solid]),
                      vmin=0, vmax=1, edgecolors='k', linewidth=linewidth, shading='flat')
    if periodic_copies:
        ax.set_xlim(0, cell[0])
        ax.set_ylim(0, cell[1])
    ax.set_aspect('equal')
