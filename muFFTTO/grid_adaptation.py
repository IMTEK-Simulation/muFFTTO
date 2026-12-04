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
method gives the vertex coordinates ``x`` and the phase of every pixel, and the
grid of the discretization is moved to them::

    from muFFTTO import domain, grid_adaptation
    disc = domain.Discretization(cell, nb_of_pixels_global=(64, 64),
                                 element_type='bilinear_rectangle', grid='adapted')
    x, phase = grid_adaptation.zecevic(disc, geometry='sinusoidal_ligaments')
    disc.grid.set_grid_deformation(x, phase=phase)

On its own, on the unit cell::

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
from scipy import ndimage

from muFFTTO import geometry as geometry_library

__all__ = ['zecevic', 'snap', 'graded', 'graded_axis', 'pixel_phase', 'image_geometry', 'otsu_threshold', 'adapt_grid',
           'project_nodes_to_interface', 'grid_quality', 'plot_grid', 'METHODS']

GAUSS = 0.5 - 0.5 / np.sqrt(3.0)          # 2-point Gauss abscissae in [0, 1]: GAUSS, 1 - GAUSS


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def _indicator(geometry, points, geometry_parameters, cell=(1.0, 1.0)):
    """Phase (0 / 1) at points [2, ...] of the cell (periodic): the geometry is evaluated on the unit cell
    ``[0, 1)^2``, stretched to the cell."""
    size = np.reshape(np.asarray(cell, dtype=float), (2,) + (1,) * (np.ndim(points) - 1))
    points = np.mod(points, size) / size
    if callable(geometry):
        return np.asarray(geometry(points), dtype=float)
    return geometry_library.get(geometry, points, **geometry_parameters)


def _signed_distance_image(geometry, fine, geometry_parameters, cell=(1.0, 1.0)):
    """Signed distance to the interface (> 0 in phase 1) on an image of pixel centres, ``fine`` pixels per unit
    length (fine x fine on the unit cell)."""
    m = [int(round(length * fine)) for length in cell]
    centres = [(np.arange(k) + 0.5) / fine for k in m]
    phase = _indicator(geometry, np.array(np.meshgrid(*centres, indexing='ij')), geometry_parameters, cell) > 0.5
    tiled = np.tile(phase, (3, 3))
    inside = ndimage.distance_transform_edt(tiled)[m[0]:2 * m[0], m[1]:2 * m[1]]
    outside = ndimage.distance_transform_edt(~tiled)[m[0]:2 * m[0], m[1]:2 * m[1]]
    return np.where(phase, inside - 0.5, -(outside - 0.5)) / fine


def _periodic_interpolation(image, points, fine=None):
    """Bilinear interpolation of a periodic image of pixel-centre values at points [2, ...]; ``fine`` pixels per unit
    length (default: the image covers the unit cell)."""
    fine = image.shape[0] if fine is None else fine
    size = np.reshape(np.asarray(image.shape, dtype=float) / fine, (2,) + (1,) * (np.ndim(points) - 1))
    u = np.mod(points, size) * fine - 0.5
    i0 = np.floor(u).astype(int)
    t = u - i0
    value = 0.0
    for di in (0, 1):
        for dj in (0, 1):
            weight = (t[0] if di else 1 - t[0]) * (t[1] if dj else 1 - t[1])
            value = value + weight * image[(i0[0] + di) % image.shape[0], (i0[1] + dj) % image.shape[1]]
    return value


class _Interface:
    """Signed distance, normal and exact projection onto the interface of a geometry."""

    def __init__(self, geometry, geometry_parameters, fine, cell=(1.0, 1.0)):
        self.geometry, self.parameters, self.fine, self.cell = geometry, geometry_parameters, fine, cell
        self.sdf = _signed_distance_image(geometry, fine, geometry_parameters, cell)
        self.normal = np.array(np.gradient(np.pad(self.sdf, 1, mode='wrap'), 1.0 / fine))[:, 1:-1, 1:-1]

    def phase(self, points):
        return _indicator(self.geometry, points, self.parameters, self.cell) > 0.5

    def distance(self, points):
        """The signed distance at points [2, ...] (interpolated)."""
        return _periodic_interpolation(self.sdf, points, self.fine)

    def normal_at(self, points):
        """The normal (gradient of the signed distance, not normalized) at points [2, ...]."""
        return np.array([_periodic_interpolation(self.normal[k], points, self.fine) for k in range(2)])

    def project(self, points, h):
        """Nearest interface points of points [2, k]: along the normal, refined by bisection."""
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


def _interface_corners(sdf, h, corner_angle, fine=None):
    """Sharp corners of the zero contour of the periodic image sdf (``fine`` pixels per unit length, default: the
    image covers the unit cell), as points [k, 2] in the cell."""
    import contourpy
    fine = sdf.shape[0] if fine is None else fine
    cell = np.asarray(sdf.shape, dtype=float) / fine
    pad = [k // 4 for k in sdf.shape]
    coordinates = [(np.arange(-p, k + p) + 0.5) / fine for k, p in zip(sdf.shape, pad)]
    padded = np.pad(sdf, ((pad[0], pad[0]), (pad[1], pad[1])), mode='wrap')
    lines = contourpy.contour_generator(coordinates[0], coordinates[1], padded.T).lines(0.0)
    window, step = h / 3.0, 1.0 / fine
    corners = []
    for line in lines:
        length = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        if length[-1] < 4 * window:
            continue
        s = np.arange(0.0, length[-1], step)
        points = np.c_[np.interp(s, length, line[:, 0]), np.interp(s, length, line[:, 1])]
        k = max(3, int(round(window / step)))
        if np.linalg.norm(line[0] - line[-1]) < 2 * step:          # closed loop: continue over the start
            points = np.r_[points[-k:], points, points[:k]]
        before = points[k:-k] - points[:-2 * k]
        after = points[2 * k:] - points[k:-k]
        cosine = np.sum(before * after, axis=1) / (np.linalg.norm(before, axis=1) * np.linalg.norm(after, axis=1))
        turn = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
        for m in np.nonzero(turn > corner_angle)[0]:
            if turn[m] >= turn[max(0, m - k):m + k + 1].max():     # local maximum
                corners.append(points[m + k])
    unique = []                                                     # the padding repeats corners
    for c in np.mod(np.array(corners).reshape(-1, 2), cell):
        if all(np.linalg.norm(np.mod(c - u + 0.5 * cell, cell) - 0.5 * cell) > h / 4 for u in unique):
            unique.append(c)
    return np.array(unique).reshape(-1, 2)


# ---------------------------------------------------------------------------
# Element geometry
# ---------------------------------------------------------------------------
def _element_corners(d_g, h):
    """Corner positions p00, p10, p01, p11 [2, nx, ny] of all elements of the grid X + d_g."""
    X = np.array(np.meshgrid(np.arange(d_g.shape[1]) * h, np.arange(d_g.shape[2]) * h, indexing='ij'))
    shift = np.array([h, 0.0])[:, None, None], np.array([0.0, h])[:, None, None]
    p00 = X + d_g
    p10 = X + shift[0] + np.roll(d_g, -1, axis=1)
    p01 = X + shift[1] + np.roll(d_g, -1, axis=2)
    p11 = X + shift[0] + shift[1] + np.roll(np.roll(d_g, -1, axis=1), -1, axis=2)
    return p00, p10, p01, p11


def _bilinear(corners, a, b):
    """Position and Jacobian of the bilinear map at the local coordinates (a, b) in [0, 1]^2."""
    p00, p10, p01, p11 = corners
    x = (1 - a) * (1 - b) * p00 + a * (1 - b) * p10 + (1 - a) * b * p01 + a * b * p11
    dx_da = (1 - b) * (p10 - p00) + b * (p11 - p01)
    dx_db = (1 - a) * (p01 - p00) + a * (p11 - p10)
    return x, dx_da[0] * dx_db[1] - dx_da[1] * dx_db[0]


def _jacobians(d_g, h):
    """(J / h^2 at the 4 Gauss points, J / h^2 at the 4 corners) of all elements."""
    corners = _element_corners(d_g, h)
    gauss = np.array([_bilinear(corners, a, b)[1] for a in (GAUSS, 1 - GAUSS) for b in (GAUSS, 1 - GAUSS)])
    corner = np.array([_bilinear(corners, a, b)[1] for a in (0.0, 1.0) for b in (0.0, 1.0)])
    return gauss / h ** 2, corner / h ** 2


def _phase_fractions(d_g, h, interface, samples=8):
    """Area of every element and the fraction of it in phase 1 (samples^2 points of the bilinear map)."""
    corners = _element_corners(d_g, h)
    t = (np.arange(samples) + 0.5) / samples
    area, phase_area = 0.0, 0.0
    for a in t:
        for b in t:
            x, jac = _bilinear(corners, a, b)
            area = area + jac
            phase_area = phase_area + jac * interface.phase(x)
    return area / samples ** 2, phase_area / np.where(area != 0, area, 1.0)


def _invalid_elements(d_g, h, min_jacobian, min_corner_jacobian=None):
    """Elements with J / h^2 < min_jacobian at a Gauss point (the only requirement of the pull-back);
    optionally also J / h^2 < min_corner_jacobian at a corner (None: corners not checked, so slightly
    non-convex elements are allowed)."""
    gauss, corner = _jacobians(d_g, h)
    bad = gauss.min(axis=0) < min_jacobian
    if min_corner_jacobian is not None:
        bad |= corner.min(axis=0) < min_corner_jacobian
    return bad


def _keep_valid(new, old, h, min_jacobian, min_corner_jacobian=None):
    """new, with the nodes around invalid elements reset to old, widened until all elements are
    valid (old must be valid, so this ends at the latest with old); returns (grid, reset nodes)."""
    reset = np.zeros(new.shape[1:], dtype=bool)
    grid = new
    for _ in range(new.shape[1] * new.shape[2]):
        bad = _invalid_elements(grid, h, min_jacobian, min_corner_jacobian)
        if not bad.any():
            break
        reset |= _element_to_node(bad)
        grid = np.where(reset, old, new)
    return grid, reset


def _element_to_node(mask):
    """Nodes touching at least one element of the element mask [nx, ny]."""
    return mask | np.roll(mask, 1, axis=0) | np.roll(mask, 1, axis=1) | np.roll(mask, (1, 1), axis=(0, 1))


def _neighbour_offsets(d_g, h):
    """Relative positions x(neighbour) - x(node) for the neighbours +x, -x, +y, -y, [4, 2, nx, ny]."""
    out = []
    for axis, sign in ((1, -1), (1, 1), (2, -1), (2, 1)):
        step = np.zeros((2, 1, 1))
        step[axis - 1] = -sign * h
        out.append(step + np.roll(d_g, sign, axis=axis) - d_g)
    return np.array(out)


def _relax_interior(d_g, fixed, h, iterations, stiffness=None, constrain=None):
    """Weighted Laplace of the node displacement (Jacobi): every free node moves to the weighted mean of the
    displacements of its four neighbours, fixed nodes kept; ``constrain(d_g)`` after every sweep (fixed components of
    nodes, e.g. on the faces of a body).

    The springs act on the displacement, ``sum_k w_k (d_k - d) = 0``, so the regular grid (``d = 0``) is the
    equilibrium and the weights only decide how far the moves of the boundary spread. Springs on the positions
    (``sum_k w_k (x_k - x) = 0``, rest length 0) would pull the whole grid towards the stiff springs at the interface
    when the weights vary; then the interface nodes cannot reach the interface without invalid elements."""
    weights = np.ones((4,) + fixed.shape) if stiffness is None else np.array(
        [np.roll(stiffness, sign, axis=axis - 1) for axis, sign in ((1, -1), (1, 1), (2, -1), (2, 1))])
    total = weights.sum(axis=0)
    for _ in range(iterations):
        neighbours = np.array([np.roll(d_g, sign, axis=axis) for axis, sign in ((1, -1), (1, 1), (2, -1), (2, 1))])
        update = np.sum(weights[:, None] * (neighbours - d_g), axis=0) / total
        d_g = np.where(fixed, d_g, d_g + update)
        if constrain is not None:
            d_g = constrain(d_g)
    return d_g


def _graph_distance(mask):
    """L1 (grid-graph) distance of every node to the nodes in mask, periodic (BFS by dilation)."""
    distance = np.where(mask, 0, -1)
    front, level = mask.copy(), 0
    while (distance < 0).any() and front.any():
        level += 1
        grown = (np.roll(front, 1, 0) | np.roll(front, -1, 0) | np.roll(front, 1, 1) | np.roll(front, -1, 1))
        front = grown & (distance < 0)
        distance[front] = level
    return np.where(distance < 0, level + 1, distance)


# ---------------------------------------------------------------------------
# Methods
# ---------------------------------------------------------------------------
def _assign_corners(corners, candidates, X, h, max_distance, cell=(1.0, 1.0)):
    """Nearest candidate node of every corner (each node once): (mask, target positions)."""
    is_corner = np.zeros(X.shape[1:], dtype=bool)
    target = np.array(X, copy=True)
    size = np.reshape(np.asarray(cell, dtype=float), (2, 1, 1))
    for c in corners:
        offset = np.mod(c[:, None, None] - X + 0.5 * size, size) - 0.5 * size     # minimum image
        distance = np.where(candidates & ~is_corner, np.linalg.norm(offset, axis=0), np.inf)
        i, j = np.unravel_index(np.argmin(distance), distance.shape)
        if distance[i, j] < max_distance:
            is_corner[i, j] = True
            target[:, i, j] = X[:, i, j] + offset[:, i, j]
    return is_corner, target


def _clean_pixel_phase(v):
    """Flip pixels with 3 or 4 of their 4 neighbours in the other phase (single-pixel features
    would collapse when the staircase is mapped onto the interface)."""
    v = v.copy()
    for _ in range(v.size):
        other = sum((np.roll(v, shift, axis) != v).astype(int) for axis in (0, 1) for shift in (1, -1))
        flip = other >= 3
        if not flip.any():
            break
        v[flip] = ~v[flip]
    return v


def _constraint(fixed_components):
    """(constrain(d_g), frozen nodes): the components that must stay 0 (None: no constraint)."""
    if fixed_components is None:
        return None, None
    return (lambda d_g: np.where(fixed_components, 0.0, d_g)), fixed_components.all(axis=0)


def _zecevic(shape, h, interface, corners, relaxation=0.3, tolerance=1e-6, min_iterations=200, max_iterations=3000,
             stiffness_b=0.5, stiffness_a=1.0, interior_sweeps=10, final_interior_iterations=500, min_jacobian=0.01,
             min_corner_jacobian=None, corner_distance=1.5, fixed_components=None):
    constrain, frozen = _constraint(fixed_components)
    X = np.array(np.meshgrid(np.arange(shape[0]) * h, np.arange(shape[1]) * h, indexing='ij'))
    v = _clean_pixel_phase(interface.phase(X + 0.5 * h))           # pixel phase on the regular grid
    phase = v.astype(float)
    # boundary edges: x-edge node(i,j)-node(i+1,j) separates pixels (i,j-1),(i,j); y-edge: (i-1,j),(i,j)
    edge_x = v != np.roll(v, 1, axis=1)
    edge_y = v != np.roll(v, 1, axis=0)
    links = np.array([edge_x, np.roll(edge_x, 1, axis=0), edge_y, np.roll(edge_y, 1, axis=1)])  # +x, -x, +y, -y
    degree = links.sum(axis=0)
    boundary = degree > 0
    candidates = boundary & (degree == 2) if frozen is None else boundary & (degree == 2) & ~frozen
    is_corner, corner_target = _assign_corners(corners, candidates, X, h, corner_distance * h, interface.cell)
    junction = (degree > 2) & ~is_corner                            # pixels touching at a corner
    if frozen is not None:
        junction &= ~frozen
    junction_target = np.array(X, copy=True)
    if junction.any():
        junction_target[:, junction] = interface.project(X[:, junction], h)
    target_fixed = np.where(is_corner, corner_target, junction_target)
    fixed_nodes = is_corner | junction
    chain = boundary & ~fixed_nodes if frozen is None else boundary & ~fixed_nodes & ~frozen
    kept = boundary if frozen is None else boundary | frozen        # not moved by the interior relaxation
    distance = _graph_distance(boundary)
    stiffness = 1.0 / (distance + stiffness_a) ** stiffness_b
    d_g = np.zeros((2,) + tuple(shape))
    # 2. boundary nodes move step by step (springs along the chains + projection), the corners and
    # junctions towards their targets, the interior relaxes in between; a move that makes an element
    # invalid is undone (safeguard)
    for iteration in range(max_iterations):
        old = d_g.copy()
        offsets = _neighbour_offsets(d_g, h)
        chain_mean = np.sum(links[:, None] * offsets, axis=0) / np.maximum(degree, 1)
        moved = X + d_g + relaxation * chain_mean
        s = interface.distance(moved)
        normal = interface.normal_at(moved)
        normal /= np.maximum(np.linalg.norm(normal, axis=0), 1e-12)
        # projection with a step limited to relaxation * h, so that the nodes come in gradually
        step = np.clip(-s, -relaxation * h, relaxation * h) * normal
        d_g = np.where(chain, moved + step - X, d_g)
        towards = target_fixed - X - d_g
        d_g = np.where(fixed_nodes, d_g + np.clip(np.linalg.norm(towards, axis=0), None, relaxation * h)
                       * towards / np.maximum(np.linalg.norm(towards, axis=0), 1e-30), d_g)
        if constrain is not None:
            d_g = constrain(d_g)
        d_g = _relax_interior(d_g, kept, h, interior_sweeps, stiffness, constrain)
        d_g, _ = _keep_valid(d_g, old, h, min_jacobian, min_corner_jacobian)
        change = np.max(np.linalg.norm((d_g - old)[:, boundary], axis=0)) / h
        if change < tolerance and iteration >= min_iterations:
            break
    # 3. exact projection of the chain nodes (small correction) and final interior relaxation
    exact = np.array(d_g, copy=True)
    exact[:, chain] = interface.project(X[:, chain] + d_g[:, chain], h) - X[:, chain]
    if constrain is not None:
        exact = constrain(exact)
    exact = _relax_interior(exact, kept, h, final_interior_iterations, stiffness, constrain)
    d_g, _ = _keep_valid(exact, d_g, h, min_jacobian, min_corner_jacobian)
    x = X + d_g
    on = np.zeros_like(boundary)
    on[boundary] = np.linalg.norm(interface.project(x[:, boundary], h) - x[:, boundary], axis=0) < 1e-3 * h
    return d_g, phase, {'nb_boundary_nodes': int(boundary.sum()), 'nb_on_interface': int(on.sum()),
                        'nb_corner_nodes': int(is_corner.sum()), 'nb_junctions': int(junction.sum()),
                        'boundary_iterations': iteration + 1}


def _snap(shape, h, interface, corners, smoothing_iterations=300, min_jacobian=0.05, corner_distance=0.75,
          fixed_components=None):
    constrain, frozen = _constraint(fixed_components)
    shape = tuple(shape)
    X = np.array(np.meshgrid(np.arange(shape[0]) * h, np.arange(shape[1]) * h, indexing='ij'))
    candidates = np.ones(shape, dtype=bool) if frozen is None else ~frozen
    is_corner, target = _assign_corners(corners, candidates, X, h, corner_distance * h, interface.cell)
    # every grid edge crossed by the interface moves its end node closer to the crossing onto it
    phase_node = interface.phase(X)
    best = np.full(shape, np.inf)
    for axis in (0, 1):
        unit = np.zeros(2)
        unit[axis] = h
        crossed = phase_node != np.roll(phase_node, -1, axis=axis)
        start = X[:, crossed]
        a, b = np.zeros(start.shape[1]), np.ones(start.shape[1])
        for _ in range(30):
            mid = 0.5 * (a + b)
            same = interface.phase(start + mid * unit[:, None]) == phase_node[crossed]
            a, b = np.where(same, mid, a), np.where(same, b, mid)
        for i, j, t in zip(*np.nonzero(crossed), 0.5 * (a + b)):
            node = (i, j) if t <= 0.5 else (((i + 1) % shape[0], j) if axis == 0 else (i, (j + 1) % shape[1]))
            distance = min(t, 1 - t) * h
            if not is_corner[node] and distance < best[node] and (frozen is None or not frozen[node]):
                best[node] = distance
                target[:, node[0], node[1]] = X[:, node[0], node[1]] + (t if node == (i, j) else t - 1) * unit
    snapped = is_corner | np.isfinite(best)
    if constrain is not None:
        target = X + constrain(target - X)                          # on a face: only along it
    kept = snapped if frozen is None else snapped | frozen
    released = 0
    while True:
        d_g = _relax_interior(np.where(snapped, target - X, 0.0), kept, h, smoothing_iterations,
                              constrain=constrain)
        bad = _invalid_elements(d_g, h, min_jacobian)
        if not bad.any():
            break
        nodes = _element_to_node(bad) & snapped
        if not nodes.any():
            break
        move = np.where(nodes, np.linalg.norm(target - X, axis=0), -1.0)
        worst = np.unravel_index(np.argmax(move), move.shape)
        snapped[worst] = False
        kept = snapped if frozen is None else snapped | frozen
        released += 1
    _, fraction = _phase_fractions(d_g, h, interface)
    return d_g, (fraction > 0.5).astype(float), {'nb_corner_nodes': int(is_corner.sum()),
                                                  'nb_snapped': int(snapped.sum()), 'nb_released': released}


METHODS = {'zecevic': _zecevic, 'snap': _snap}


def project_nodes_to_interface(d_g, geometry, radius=0.5, geometry_parameters=None, min_jacobian=0.01,
                               relax_iterations=200, max_rounds=20, interface=None, verbose=True, cell=None):
    """Move every node closer than radius h to the interface onto it (nearest point).

    A post-processing step for any grid (e.g. the 'zecevic' grid), in rounds:

    1. nodes on the interface (exact projection moves them < 1e-6 h) are fixed; the free nodes closer than radius h
       are projected onto the interface and fixed as well;
    2. the remaining free nodes are relaxed (Laplace springs, fixed nodes kept), so that the
       elements around the projected nodes can take the new shape;
    3. if an element is invalid (J / h^2 < min_jacobian at a Gauss point, or a folded corner),
       the projected node of it with the largest move is released, and 2-3 are repeated;
    4. next round, until no free node is closer than radius h.

    The element phases are not changed. ``cell``: as for :func:`adapt_grid`. Returns (d_g, info).
    """
    geometry_parameters = geometry_parameters or {}
    shape = d_g.shape[1:]
    cell, h, fine = _unit_cell(shape, cell)
    interface = interface or _Interface(geometry, geometry_parameters, fine, cell)
    X = np.array(np.meshgrid(np.arange(shape[0]) * h, np.arange(shape[1]) * h, indexing='ij'))
    # exactly on the interface: the exact projection does not move the node (the signed distance
    # image is only accurate to ~1 / fine, too coarse for this test)
    x = (X + d_g).reshape(2, -1)
    on_interface = (np.linalg.norm(interface.project(x, h) - x, axis=0) < 1e-6 * h).reshape(shape)
    # nodes already exactly on the interface (from the method) and released nodes are not touched again
    fixed = on_interface.copy()
    released = np.zeros_like(fixed)
    nb_projected, nb_released = 0, 0
    for round_ in range(max_rounds):
        x = X + d_g
        close = (np.abs(interface.distance(x)) < radius * h) & ~fixed & ~released
        if not close.any():
            break
        new = np.array(d_g, copy=True)
        new[:, close] = interface.project(x[:, close], h) - X[:, close]
        move = np.where(close, np.linalg.norm(new - d_g, axis=0), 0.0)
        projected = close.copy()
        while True:
            candidate = _relax_interior(new, fixed | projected, h, relax_iterations)
            bad = _invalid_elements(candidate, h, min_jacobian)
            nodes = _element_to_node(bad) & projected
            if not bad.any() or not nodes.any():
                break
            # release, per invalid element, its projected node with the largest move
            for i, k in zip(*np.nonzero(bad)):
                corners = [((i + a) % shape[0], (k + b) % shape[1]) for a in (0, 1) for b in (0, 1)]
                corners = [c for c in corners if projected[c]]
                if corners:
                    worst = max(corners, key=lambda c: move[c])
                    projected[worst] = False
                    released[worst] = True
                    new[:, worst[0], worst[1]] = d_g[:, worst[0], worst[1]]
        d_g = candidate
        fixed |= projected
        nb_projected += int(projected.sum())
    nb_released = int(released.sum())
    still_close = (np.abs(interface.distance(X + d_g)) < radius * h) & ~fixed
    info = {'nb_projected': nb_projected, 'nb_released': nb_released, 'rounds': round_ + 1,
            'nb_close_not_on_interface': int(still_close.sum())}
    if verbose:
        print('projection onto the interface: ' + ', '.join(f'{k} {v}' for k, v in info.items()))
    return d_g, info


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
    """Conformal grid for a two-phase geometry.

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
        Components of the node displacement that stay 0: both for a node that must not move, the normal one for a
        node that may slide along a plane (e.g. on a face of a body).
    **options
        Method options (see ``_zecevic`` / ``_snap``).

    Returns
    -------
    d_g : ndarray [2, nx, ny]
        Node displacement of the grid.
    phase : ndarray [nx, ny]
        Phase (0 / 1) of every element.
    info : dict
        Method statistics and :func:`grid_quality`.
    """
    shape = tuple(int(k) for k in np.broadcast_to(np.atleast_1d(nb_pixels), (2,)))
    cell, h, fine = _unit_cell(shape, cell, fine)
    geometry_parameters = geometry_parameters or {}
    interface = _Interface(geometry, geometry_parameters, fine, cell)
    corners = _interface_corners(interface.sdf, h, corner_angle, fine)
    d_g, phase, info = METHODS[method](shape, h, interface, corners, fixed_components=fixed_components, **options)
    min_gauss = _jacobians(d_g, h)[0].min()
    if not min_gauss > 0.0:
        raise RuntimeError(f'{method} grid {shape[0]} x {shape[1]} is not valid: min J / h^2 at the Gauss points '
                           f'{min_gauss:.3g}')
    info.update(grid_quality(d_g, phase, geometry, geometry_parameters, interface=interface, cell=cell))
    info.update(method=method, nb_corners_found=len(corners), corners=corners)
    if verbose:
        print(f'{method} grid {shape[0]} x {shape[1]}: ' + ', '.join(f'{key} {value:.4g}' if isinstance(value, float) else
                                                   f'{key} {value}' for key, value in info.items()
                                                   if key not in ('corners', 'method')))
    return d_g, phase, info


# ---------------------------------------------------------------------------
# The methods for a discretization: vertex coordinates for grid.set_grid_deformation
# ---------------------------------------------------------------------------
def zecevic(discretization, geometry, geometry_parameters=None, boundary='sliding', grading=None, cache=None,
            **options):
    """Interface-fitted grid of Zecevic et al. (see the module docstring) for ``discretization``.

    Returns the vertex coordinates ``x [2, Nx, Ny]`` and the phase ``[Nx, Ny]`` (0 / 1) of every pixel, the
    input of ``discretization.grid.set_grid_deformation(x, phase=phase)``. ``geometry`` (on the unit cell, stretched
    to the cell of the discretization), ``geometry_parameters`` and ``options`` as in :func:`adapt_grid`, e.g.
    ``min_jacobian``, ``verbose``. Computed on MPI rank 0 and broadcast, so every rank gets the same grid.

    A body with faces (:class:`muFFTTO.domain.Domain`): the geometry is given on the body (its unit cell, stretched
    to the body), the void frame does not move, and the nodes of a face slide along it (``boundary='sliding'``, the
    face stays planar) or stay where they are (``'fixed'``).

    ``grading``: a dict ``{'focus': ..., 'strength': ...}`` as for :func:`graded`. The grid is then fitted to the
    interface *and* graded: the fit is done in the coordinates of the graded grid (on the geometry pulled back by the
    graded map), and the fitted grid is graded, ``x = graded map(X + d_fit)``. The nodes of the fit stay on the
    interface, because the graded map maps the pulled-back interface onto the interface.

    ``cache``: a folder. The grid is stored there and read again by a later call with the same parameters (the
    method, the grid, the cell, ``boundary``, ``grading``, the options and the geometry sampled on the image of the
    signed distance), instead of being computed again.
    """
    return _vertex_coordinates(discretization, geometry, 'zecevic', geometry_parameters, options, boundary, grading,
                               cache)


def snap(discretization, geometry, geometry_parameters=None, boundary='sliding', grading=None, cache=None, **options):
    """Nodes snapped onto the interface (see the module docstring) for ``discretization``; returns ``x, phase``
    and treats a body with faces, ``grading`` and ``cache`` as :func:`zecevic`."""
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
    """A grid graded towards a point, a line or a plane: the vertex coordinates ``x [dim, Nx, Ny(, Nz)]`` for
    ``discretization.grid.set_grid_deformation(x)`` (2D and 3D).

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
    material at its centre on the graded grid (:func:`pixel_phase`). Every MPI rank computes the same grid.
    """
    disc = discretization
    dim = disc.domain_dimension
    shape = (dim,) + (1,) * dim
    t = np.indices(disc.nb_of_pixels_global, dtype=float) / np.reshape(disc.nb_of_pixels_global, shape)
    return _graded_cell_map(disc, focus, strength)(t) * np.reshape(np.asarray(disc.domain_size, dtype=float), shape)


def pixel_phase(discretization, geometry, x=None, geometry_parameters=None):
    """The phase (0 / 1) of every pixel of the grid with the vertices ``x [dim, Nx, Ny(, Nz)]`` (default: the
    regular grid): the geometry at the centre of the pixel (the mean of its corners), ``[Nx, Ny(, Nz)]``, the whole
    grid.

    ``geometry`` and ``geometry_parameters`` as for :func:`zecevic`: a name from :func:`muFFTTO.geometry.available`
    or a callable ``phase(points)``, on the unit cell stretched to the cell (to the body for a body with faces; the
    void frame gets the phase of the nearest body point). E.g. the phase on a graded grid."""
    disc = discretization
    dim = disc.domain_dimension
    shape = (dim,) + (1,) * dim

    def column(values):
        return np.reshape(np.asarray(values, dtype=float), shape)

    X = np.indices(disc.nb_of_pixels_global, dtype=float) * column(disc.pixel_size)
    d = 0.0 * X if x is None else np.asarray(x, dtype=float) - X     # periodic: pixel i has the vertices i and i + 1
    corners = [np.roll(d, [-k for k in offset], axis=tuple(range(1, dim + 1)))
               for offset in itertools.product((0, 1), repeat=dim)]
    centre = X + 0.5 * column(disc.pixel_size) + np.mean(corners, axis=0)
    t = np.mod(centre / column(disc.domain_size), 1.0)                                   # fractions of the cell
    s = np.clip((t * column(disc.nb_of_pixels_global) - column(disc.body_pixel_offset))
                / column(disc.nb_body_pixels), 0.0, np.nextafter(1.0, 0.0))             # fractions of the body
    if callable(geometry):
        return (np.asarray(geometry(s), dtype=float) > 0.5).astype(float)
    return (geometry_library.get(geometry, s, **(geometry_parameters or {})) > 0.5).astype(float)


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
    the body the phase of its nearest point, so that the faces are not interfaces), and the fixed components of the
    vertices (frame: both; faces: the normal one, or both for ``boundary='fixed'``). A periodic cell: unchanged."""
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

    index = np.indices(tuple(disc.nb_of_pixels_global))            # the vertices, in pixel units
    fixed = np.zeros((2,) + index.shape[1:], dtype=bool)
    for axis in non_periodic:
        lower = disc.body_pixel_offset[axis]
        upper = lower + disc.nb_body_pixels[axis]
        fixed[:, (index[axis] < lower) | (index[axis] > upper)] = True                  # the void frame
        on_face = (index[axis] == lower) | (index[axis] == upper)
        if boundary == 'fixed':
            fixed[:, on_face] = True
        else:
            fixed[axis, on_face] = True                                                  # slides along the face
    return on_body, None, fixed


def _cache_file(cache, discretization, method, geometry, parameters, boundary, grading, options):
    """The file of the grid in the folder ``cache``: named by a hash of the parameters and of the geometry sampled
    where the method samples it (the pixels of the signed-distance image), so that a callable geometry is recognized
    by what it is, not by its name."""
    nb_pixels = tuple(discretization.nb_of_pixels_global)
    cell, _, fine = _unit_cell(nb_pixels, None, options.get('fine'))
    centres = [(np.arange(int(round(length * fine))) + 0.5) / fine for length in cell]
    sample = _indicator(geometry, np.array(np.meshgrid(*centres, indexing='ij')), parameters or {}, cell) > 0.5
    text = repr((method, nb_pixels, tuple(np.asarray(discretization.domain_size, dtype=float)),
                 discretization.body_pixel_offset, boundary, grading,
                 sorted((key, value) for key, value in options.items() if key != 'verbose')))
    key = hashlib.sha1(text.encode() + np.packbits(sample).tobytes()).hexdigest()[:16]
    return os.path.join(cache, f'{method}_{nb_pixels[0]}x{nb_pixels[1]}_{key}.npz')


def _vertex_coordinates(discretization, geometry, method, geometry_parameters, options, boundary='sliding',
                        grading=None, cache=None):
    if discretization.domain_dimension != 2:
        raise NotImplementedError(f'grid_adaptation.{method}: 2D only')
    result = None
    if discretization.communicator.rank == 0:          # the adaptation is serial: run it once and broadcast it
        nb_pixels = tuple(discretization.nb_of_pixels_global)
        geometry_on_cell, parameters, fixed = _body_geometry_and_constraints(discretization, geometry,
                                                                             geometry_parameters, boundary)
        grade = None
        if grading is not None:                        # fit in the graded coordinates: the geometry pulled back
            grade = _graded_cell_map(discretization, **grading)
            physical_geometry, physical_parameters = geometry_on_cell, parameters or {}

            def geometry_on_cell(t):
                return _indicator(physical_geometry, grade(t), physical_parameters)

            parameters = None
        file = None if cache is None else _cache_file(cache, discretization, method, geometry_on_cell, parameters,
                                                      boundary, grading, options)
        if file is not None and os.path.exists(file):
            with np.load(file) as stored:
                result = (stored['x'], stored['phase'])
        else:
            d_g, phase, _ = adapt_grid(nb_pixels, geometry_on_cell, method=method, geometry_parameters=parameters,
                                       fixed_components=fixed, **options)
            cell = np.reshape(np.asarray(nb_pixels) / max(nb_pixels), (2, 1, 1))   # the cell of adapt_grid
            t = (np.indices(nb_pixels) / np.reshape(nb_pixels, (2, 1, 1)) * cell + d_g) / cell  # fractions of the cell
            if grade is not None:
                t = grade(t)
            result = (t * np.reshape(np.asarray(discretization.domain_size, dtype=float), (2, 1, 1)), phase)
            if file is not None:
                os.makedirs(cache, exist_ok=True)
                np.savez(file, x=result[0], phase=result[1])
    return discretization.communicator.bcast(result, root=0)


def grid_quality(d_g, phase, geometry, geometry_parameters=None, interface=None, samples=8, cell=None):
    """Geometric quality of a grid with element phases.

    Returns a dict: ``solid_fraction`` (area of phase 1), ``exact_fraction``,
    ``misassigned_area`` (area of the elements in the wrong phase, by sampling the
    bilinear maps), ``nb_cut`` (elements with 2-98 % of the other phase),
    ``min_gauss_J`` / ``min_corner_J`` (J / h^2), ``max_move`` (max |d_g| / h).
    """
    geometry_parameters = geometry_parameters or {}
    cell, h, fine = _unit_cell(d_g.shape[1:], cell)
    interface = interface or _Interface(geometry, geometry_parameters, fine, cell)
    area, fraction = _phase_fractions(d_g, h, interface, samples)
    wrong = np.where(phase > 0.5, 1.0 - fraction, fraction)
    gauss, corner = _jacobians(d_g, h)
    return {'solid_fraction': float(np.sum(area * (phase > 0.5))), 'exact_fraction': float(np.mean(interface.sdf > 0)),
            'misassigned_area': float(np.sum(area * wrong)), 'nb_cut': int(np.sum((wrong > 0.02))),
            'min_gauss_J': float(gauss.min()), 'min_corner_J': float(corner.min()),
            'max_move': float(np.abs(d_g).max() / h)}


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
