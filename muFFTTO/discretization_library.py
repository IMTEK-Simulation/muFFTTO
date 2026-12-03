"""
Finite-element reference elements for periodic pixel/voxel grids.

This module builds the per-pixel discrete operators that muFFTTO uses to
assemble FEM-type operators on a regular periodic grid with FFT-based
(stencil/convolution) machinery:

* ``N``  -- shape-function values at quadrature points (interpolation operator),
* ``B``  -- physical shape-function gradients at quadrature points
  (gradient operator, used e.g. for strain = sym(grad u) or temperature gradient),
* ``H``  -- physical shape-function Hessians at quadrature points,
* ``L``  -- physical shape-function Laplacians at quadrature points.

Every element is described by a user-written ``shape_functions(xi)`` written in
``jax.numpy``; first and second derivatives are obtained by automatic
differentiation (``jax.jacobian`` / ``jax.hessian``) once at construction time.
Because every pixel of a regular grid is an identical copy of the reference
pixel (affine map with a constant Jacobian), the operators only need to be
computed for a single pixel and are then applied as periodic stencils.

Array layout of the stencil tensors
-----------------------------------
The returned operator arrays have the layout ``[d, (e,) q, n, i, j, (k)]``:

* ``d, e`` : physical direction(s) of the derivative (absent for ``N``; ``N`` and
  ``L`` carry a leading dummy axis of size 1 instead),
* ``q``    : quadrature point inside the pixel,
* ``n``    : index of the "unique" nodal degree of freedom owned by a pixel
  (``nb_nodes_per_pixel``; 1 for linear elements, >1 for quadratic ones),
* ``i, j, k`` : pixel offsets (0 or 1) in x, y, z. Entry ``[..., n, i, j, k]`` is
  the contribution of nodal DOF ``n`` of the pixel shifted by ``(i, j, k)``
  relative to the current pixel. These axes are interpreted literally as the
  stencil shape by ``muGrid.GenericLinearOperator`` (see ``domain.py``).

Supported element types (keys of ``_ELEMENT_FACTORIES``)
-------------------------------------------------------
``linear_1D``, ``quadratic_1D``, ``bilinear_rectangle``, ``biquadratic_rectangle``,
``biquadratic_rectangle_lobatto``, ``trilinear_hexahedron``, ``trilinear_hexahedron_1Q``, ``linear_triangles``,
``linear_triangles_tilled``.
"""
import jax
import jax.numpy as jnp
import numpy as np
import warnings
# Double precision in JAX (default is float32), needed so AD-derived stencils match numpy precision.
jax.config.update("jax_enable_x64", True)


# ---------------------------------------------------------------------------
# Shared helper for tensor construction
# ---------------------------------------------------------------------------

def _unflatten_node_axis_to_stencil(values_q_n_and_leading, node_layout, n_leading_dim_axes):
    """
    Transform a flat-node-indexed array into a stencil-layout array.

    .. note::
       Currently not called anywhere: the element factories now return shape
       functions that already have the stencil layout ``(n_np, *offsets)``, so
       ``Element._compute_*`` only move axes. The helper is kept for reference
       and for elements that would return a flat node vector.

    This helper replaces the duplicated reshape/moveaxis/expand_dims blocks that appear
    when building B_grad, H_hess, and N tensors from flat per-quadrature-point node vectors.
    The transformation preserves a critical invariant: the trailing `*node_layout` axes are
    not an arbitrary flattening — they are literal per-spatial-dimension multi-indices that
    two independent downstream code paths both depend on:

    1. muGrid.GenericLinearOperator (muFFTTO/domain.py:137,140) treats these axes directly
       as the stencil_shape of an FFT-convolution kernel, where axis k has size node_layout[k]
       and represents a pixel offset of 0..node_layout[k]-1 in direction k.

    2. Hand-written code in domain.py (e.g. evaluate_field_at_quad_points)
       iterates `for pixel_node in np.ndindex(*node_layout)` and uses the SAME tuple both to
       index these tensors' trailing axes AND as a literal shift vector for FFT rolling.
       A node at multi-index (1,0) must mean "+1 pixel in direction 0, +0 elsewhere".

    Consequence: never reorder these axes, never replace the Fortran flat-index convention
    without also updating every shape_functions implementation, and never treat node_layout
    as "just an arbitrary flattening of n_nodes".

    Parameters
    ----------
    values_q_n_and_leading : ndarray, shape (n_qp, n_nodes, *([dim]*n_leading_dim_axes))
        The input array with axes: quadrature point (q), flat node index (n, following
        Fortran order over node_layout), and zero or more trailing physical-direction axes
        (e.g., d for gradients, d,e for Hessians).

    node_layout : tuple of int, shape (dim,)
        Number of nodes per spatial direction (e.g., (2,2) for Q1-2D, would be (3,3) for Q2-2D).
        The flat node index is related to the multi-index via np.ravel_multi_index(..., order='F').

    n_leading_dim_axes : int, in {0, 1, 2}
        Number of trailing physical-direction axes: 0 for shape-function values (N),
        1 for gradients (B), 2 for Hessians (H).

    Returns
    -------
    ndarray, shape (*([dim]*n_leading_dim_axes), n_qp, 1, *node_layout)
        Physical-direction axes (if any) moved to the front in their original relative order,
        followed by the quadrature point axis (q), followed by a size-1 "unique nodes per pixel"
        axis, followed by the node axis unraveled into node_layout multi-index axes.

    Raises
    ------
    AssertionError
        If ``n_nodes != prod(node_layout)`` or the input has the wrong number of axes.
    """
    n_qp = values_q_n_and_leading.shape[0]
    n_nodes = values_q_n_and_leading.shape[1]

    # Sanity checks (never trip on correct input, safe to leave in)
    assert n_nodes == np.prod(node_layout), (
        f'Flat node axis size {n_nodes} != prod(node_layout)={np.prod(node_layout)}; '
        f'check that shape_functions returns correct number of nodes.'
    )
    assert values_q_n_and_leading.ndim == 2 + n_leading_dim_axes, (
        f'Input shape {values_q_n_and_leading.shape} incompatible with n_leading_dim_axes={n_leading_dim_axes}'
    )

    # Reshape the flat node axis into node_layout, using Fortran order.
    # This unravels axis 1 into dim new axes, leaving axis 0 (q) and trailing axes untouched.
    reshaped = values_q_n_and_leading.reshape(
        n_qp, *node_layout, *values_q_n_and_leading.shape[2:], order='F'
    )

    # Move trailing physical-direction axes to the front (no-op when n_leading_dim_axes==0).
    if n_leading_dim_axes > 0:
        reshaped = np.moveaxis(
            reshaped,
            source=list(range(-n_leading_dim_axes, 0)),
            destination=list(range(n_leading_dim_axes))
        )

    # Insert a size-1 axis for "nb_unique_nodes_per_pixel" right after the q axis.
    result = np.expand_dims(reshaped, axis=n_leading_dim_axes + 1)

    return result


# ---------------------------------------------------------------------------
# Integration with the existing discretization API
# ---------------------------------------------------------------------------

# Maps the public element-type string (as passed to Discretization / domain) to a
# factory building the corresponding `Element` from the pixel size of the domain.
_ELEMENT_FACTORIES = {
    'linear_1D': lambda domain: Element.linear_1d(domain.pixel_size),
    'quadratic_1D': lambda domain: Element.quadratic_1D(domain.pixel_size),
    'bilinear_rectangle': lambda domain: Element.bilinear_quad(domain.pixel_size),
    'biquadratic_rectangle': lambda domain: Element.biquadratic_quad(domain.pixel_size),
    # the same Q9 element with 3 x 3 Gauss-Lobatto quadrature (points at the nodes)
    'biquadratic_rectangle_lobatto': lambda domain: Element.biquadratic_quad(domain.pixel_size, quadrature='lobatto'),
    'trilinear_hexahedron': lambda domain: Element.trilinear_hex(domain.pixel_size),
    'trilinear_hexahedron_1Q': lambda domain: Element.trilinear_hex_1Q(domain.pixel_size),
    # the same one-point element; Discretization adds the hourglass control (muFFTTO.hourglass_control)
    'trilinear_hexahedron_1Q_hg': lambda domain: Element.trilinear_hex_1Q(domain.pixel_size),
    'linear_triangles': lambda domain: Element.linear_triangle(domain.pixel_size),
    'linear_triangles_tilled': lambda domain: Element.linear_triangle_tilled(domain.pixel_size),
}


def get_shape_function_gradient_matrix(domain, element_type):
    """
    Compute and attach FEM element data to `domain`.
    Drop-in replacement for discretization_library.get_shape_function_gradient_matrix.

    Builds the reference :class:`Element` for ``element_type`` using
    ``domain.pixel_size`` and copies its quadrature data and stencil operators
    onto ``domain`` as attributes. Nothing is returned; ``domain`` is modified
    in place.

    Parameters
    ----------
    domain : object (typically ``muFFTTO.domain.Discretization``)
        Must provide ``pixel_size`` (array-like, shape (dim,)), the physical size
        of one pixel/voxel.
    element_type : str
        One of the keys of ``_ELEMENT_FACTORIES``: ``'linear_1D'``,
        ``'quadratic_1D'``, ``'bilinear_rectangle'``, ``'biquadratic_rectangle'``,
        ``'trilinear_hexahedron'``, ``'trilinear_hexahedron_1Q'``,
        ``'linear_triangles'``, ``'linear_triangles_tilled'``.

    Raises
    ------
    ValueError
        If ``element_type`` is not implemented.

    Notes
    -----
    Attributes set on ``domain``:

    * ``quad_points_coord`` (dim, n_qp): physical quadrature point coordinates
      within one pixel, measured from the pixel's lower-left corner.
    * ``quad_points_coord_parametric`` (dim, n_qp): reference coordinates.
    * ``quadrature_weights`` (n_qp,): physical weights (sum = pixel volume).
    * ``nb_quad_points_per_pixel`` (int).
    * ``nb_nodes_per_pixel`` (int): unique nodal DOFs owned by one pixel.
    * ``jacobian_of_pixel`` (dim, dim): J = dx/dxi of the reference-to-pixel map.
    * ``N_at_quad_points_dqnijk`` (1, n_qp, n_np, *offsets): interpolation stencil.
    * ``B_grad_at_pixel_dqnijk`` (dim, n_qp, n_np, *offsets): gradient stencil.
    * ``H_hess_at_pixel_deqnijk`` (dim, dim, n_qp, n_np, *offsets): Hessian stencil.
    * ``L_laplace_at_pixel_eqnijk`` (1, n_qp, n_np, *offsets): Laplacian stencil.

    ``*offsets`` is ``(2,)*dim`` for every element in this module (nodes at pixel
    offset 0 and +1 in each direction).
    """
    if element_type not in _ELEMENT_FACTORIES:
        raise ValueError(f'Element type {element_type} is not implemented')

    element = _ELEMENT_FACTORIES[element_type](domain)

    domain.quad_points_coord = element.quad_points_coord_physical
    domain.quad_points_coord_parametric = element.quad_points_coord_parametric
    domain.quadrature_weights = element.quadrature_weights
    domain.nb_quad_points_per_pixel = element.quadrature_weights.shape[0]
    # this does not mean corners of rectangle. This means uniques nodes associated with each pixel.
    # typically, this is 1
    domain.nb_nodes_per_pixel = element.nb_nodes_per_pixel
    # nb_nodes_per_pixel is the size of the 'n' axis in N/B/H tensors: 1 for linear elements,
    # 2 for quadratic_1D, 4 for biquadratic_rectangle (Q9). domain.py uses it to size nodal fields.
    # domain.N_basis_interpolator_array = element.N_basis_interpolator_array
    domain.jacobian_of_pixel = element.jacobian_of_pixel

    domain.N_at_quad_points_dqnijk = element.N_at_quad_points_dqnijk
    domain.B_grad_at_pixel_dqnijk = element.B_grad_at_pixel_dqnijk

    domain.H_hess_at_pixel_deqnijk = element.H_hess_at_pixel_deqnijk
    domain.L_laplace_at_pixel_eqnijk = element.L_laplace_at_pixel_eqnijk


# ---------------------------------------------------------------------------
# Element class
# ---------------------------------------------------------------------------

class Element:
    """
    FEM reference element for a regular grid.

    On a regular grid the Jacobian J = dx/dxi is constant (or piecewise
    constant for triangles), so shape function gradients need to be computed
    only once at construction time.  AD via jax.jacobian differentiates the
    user-supplied shape_functions automatically.

    Instantiate through the factory classmethods, e.g.:
        element = Element.bilinear_quad(pixel_size=[0.1, 0.1])

    Shape-function convention
    -------------------------
    ``shape_functions(xi)`` must return an array of shape ``(n_np, *offsets)``,
    NOT a flat vector: entry ``[n, i, j, (k)]`` is the shape function attached
    to nodal DOF ``n`` of the pixel located at offset ``(i, j, (k))`` from the
    current pixel (offset 0 = this pixel, 1 = next pixel in that direction).
    For Q1 elements ``n_np = 1`` and ``[0, i, j]`` is simply the corner node
    ``(i, j)`` of the pixel. Periodicity is handled by the stencil application,
    so each pixel only "owns" the DOFs at its lower-left node (plus, for
    quadratic elements, its edge-mid/centre nodes).

    Attributes
    ----------
    pixel_size : ndarray, shape (dim,)
    dim : int
    quadrature_weights : ndarray, shape (n_qp,)
        Physical quadrature weights (already multiplied by det J).
    quad_points_coord_parametric : ndarray, shape (dim, n_qp)
    quad_points_coord_physical : ndarray, shape (dim, n_qp)
    jacobian_of_pixel : ndarray, shape (dim, dim)
    nb_nodes_per_pixel : int
    node_layout : tuple of int
        Only used for a sanity check of the total number of shape functions.
    shape_functions : callable
    N_at_quad_points_dqnijk : ndarray, shape (1, n_qp, n_np, *offsets)
    B_grad_at_pixel_dqnijk : ndarray, shape (dim, n_qp, n_np, *offsets)
    H_hess_at_pixel_deqnijk : ndarray, shape (dim, dim, n_qp, n_np, *offsets)
    L_laplace_at_pixel_eqnijk : ndarray, shape (1, n_qp, n_np, *offsets)
    """

    def __init__(self,
                 shape_functions,
                 quadrature_points_qd,
                 quadrature_weights_physical_q,
                 jacobian_inv_per_quadrature_point_qij,
                 pixel_size,
                 quadrature_points_physical_qd,
                 jacobian_of_pixel,
                 nb_nodes_per_pixel=1,
                 node_layout=None):
        """
        Parameters
        ----------
        shape_functions : callable
            Maps parametric coordinates xi : (dim,) -> N : (n_np, *offsets)
            (see class docstring; the total size must equal prod(node_layout)).
            Must use jax.numpy so jax.jacobian / jax.hessian can trace it.
        quadrature_points_qd : ndarray, shape (n_qp, dim)
            Parametric coordinates of quadrature points on the reference element.
        quadrature_weights_physical_q : ndarray, shape (n_qp,)
            Integration weights in physical space (reference weight * det J).
        jacobian_inv_per_quadrature_point_qij : ndarray, shape (n_qp, dim, dim)
            Inverse Jacobian J^{-1} = dxi/dx at each quadrature point,
            entry [q, e, d] = dxi_e/dx_d. Must be identical for all q (affine map),
            otherwise the Hessian/Laplacian computation raises NotImplementedError.
        pixel_size : array-like, shape (dim,)
            Physical size of one pixel/voxel.
        quadrature_points_physical_qd : ndarray, shape (n_qp, dim)
            Physical coordinates of quadrature points within one pixel (from its corner).
            Supplied explicitly by each factory because the reference-to-physical mapping
            differs between element families ([-1,1] for quads, [0,1] for triangles).
        jacobian_of_pixel : ndarray, shape (dim, dim)
            Jacobian J = dx/dxi of the (affine) reference-to-pixel map; stored only.
        nb_nodes_per_pixel : int, optional
            Number of unique nodal DOFs owned by one pixel (size of the ``n`` axis).
            Default 1 (linear elements).
        node_layout : tuple of int, optional
            Expected shape of the shape-function output; only its product is
            checked against the number of shape functions returned.
            Default None means (2,...,2) (one entry per pixel direction).

        Notes
        -----
        The constructor immediately evaluates N, B, H and the Laplacian at all
        quadrature points (see ``_compute_element_matrices``,
        ``_compute_hessian_matrices``, ``_compute_laplacian_matrices``).
        """
        self.pixel_size = np.asarray(pixel_size, dtype=float)
        self.quadrature_weights = quadrature_weights_physical_q

        # Stored as (dim, n_qp) to match the existing API convention
        self.quad_points_coord_parametric = quadrature_points_qd.T
        self.quad_points_coord_physical = quadrature_points_physical_qd.T
        self.jacobian_of_pixel = jacobian_of_pixel
        self.nb_nodes_per_pixel = nb_nodes_per_pixel
        # Store shape functions for later evaluation at arbitrary points
        self.shape_functions = shape_functions
        self.dim = len(np.asarray(pixel_size))

        # Store node_layout: geometry of nodes per pixel per spatial direction
        self.node_layout = tuple(node_layout) if node_layout is not None else tuple([2] * self.dim)

        # Create N_basis_interpolator_array: callable for each node position
        # self.N_basis_interpolator_array = self._make_shape_function_array()

        self._compute_element_matrices(
            shape_functions=shape_functions,
            quadrature_points=quadrature_points_qd,
            jacobian_inv_per_quadrature_point=jacobian_inv_per_quadrature_point_qij,
        )
        self._compute_hessian_matrices(
            shape_functions=shape_functions,
            quadrature_points=quadrature_points_qd,
            jacobian_inv_per_quadrature_point=jacobian_inv_per_quadrature_point_qij,
        )
        self._compute_laplacian_matrices(
            shape_functions=shape_functions,
            quadrature_points=quadrature_points_qd,
            jacobian_inv_per_quadrature_point=jacobian_inv_per_quadrature_point_qij,
        )


    def _make_shape_function_array(self):
        """
        Create an array of callables for each node position, indexed by spatial multi-index.

        Each callable re-evaluates shape_functions at given parametric coordinates
        (unavoidable: the external contract requires each entry to be independent),
        but extracts its value by precomputed flat index rather than reshaping the
        entire vector on every call. This is mathematically equivalent to
        N.reshape(node_layout, order='F')[node_position] but more efficient and clearer.

        Returns
        -------
        ndarray of object, shape node_layout
            ``result[node_position](*xi)`` returns the value of that node's shape
            function at parametric point ``xi``.

        Notes
        -----
        Currently unused (its call in ``__init__`` is commented out). It assumes
        ``shape_functions`` returns a FLAT node vector; with the current
        stencil-shaped output ``(n_np, *offsets)``, ``N[flat_index]`` would index
        the ``n_np`` axis instead, so it would need updating before reuse.
        """
        result = np.empty(self.node_layout, dtype=object)

        for node_position in np.ndindex(self.node_layout):
            # Precompute the flat index for this node position (Fortran order),
            # then use it to extract the value directly instead of reshaping.
            flat_index = np.ravel_multi_index(node_position, self.node_layout, order='F')

            def evaluator(*coords, flat_index=flat_index):
                # Must match the Fortran node-flattening convention shape_functions uses
                xi = np.array(coords)
                N = np.array(self.shape_functions(jnp.array(xi)))
                return N[flat_index]

            result[node_position] = evaluator

        return result

    def _compute_element_matrices(self,
                                  shape_functions,
                                  quadrature_points,
                                  jacobian_inv_per_quadrature_point):
        """
        Use AD to compute B_grad and N at all quadrature points.

        Parameters
        ----------
        shape_functions : callable
            xi (dim,) -> N (n_np, *offsets), written in jax.numpy.
        quadrature_points : ndarray, shape (n_qp, dim)
            Parametric quadrature points.
        jacobian_inv_per_quadrature_point : ndarray, shape (n_qp, dim, dim)
            J^{-1}[q, e, d] = dxi_e/dx_d.

        Fills
        -----
        self.B_grad_at_pixel_dqnijk : shape (dim, n_qp, n_np, *offsets)
            Physical-space shape function gradients.
            B[d, q, n_np, i, j, k] = dN_{n,ijk} / dx_d  evaluated at quadrature point q.
        self.N_at_quad_points_dqnijk : shape (1, n_qp, n_np, *offsets)
            Shape function values at quadrature points; the leading size-1 axis
            is the (single) output component of the interpolation operator.

        Raises
        ------
        AssertionError
            If the number of shape functions differs from prod(node_layout).
        """
        n_quadrature_points, dim = quadrature_points.shape

        # AD: shape_functions maps R^dim -> R^(n_np x offsets),
        # jacobian gives dN/dxi with shape (n_np, *offsets, dim) (derivative axis appended last)
        dN_dxi_func = jax.jacobian(shape_functions)

        # Evaluate N and dN/dxi at every quadrature point
        N_at_quadrature_points_qnijk = []  # will become (n_qp, ,IJK)
        dN_dxi_at_quadrature_points_qnijkd = []  # will become (n_qp, n_nodes, IJK, directopm of derivative)

        for quadrature_point in quadrature_points:
            # quadrature points position  (xi, eta, ..)
            xi = jnp.array(quadrature_point)
            # Shape function in quadrature point  #
            N_at_quadrature_points_qnijk.append(np.array(shape_functions(xi)))
            # Gradient of shape functions in quadrature point
            dN_dxi_at_quadrature_points_qnijkd.append(np.array(dN_dxi_func(xi)))

        # this is in parametric domain
        N_at_quadrature_points_qnijk = np.array(
            N_at_quadrature_points_qnijk)  # (n_qp, n,I J K)
        dN_dxi_at_quadrature_points_qnijkd = np.array(dN_dxi_at_quadrature_points_qnijkd)  # (n_qp, n_np, *offsets, dim)

        # Transform parametric gradients to physical gradients:
        # We only consider linear  transformation of the parametric pixel. Not general isoparametric like in standard fem
        #   dN/dx_d = sum_e (dN/dxi_e) * (dxi_e/dx_d),  where J^{-1}[e, d] = dxi_e/dx_d
        # einsum axes: q=quadrature point, n=node, e=parametric dir, d=physical dir
        dN_dx_at_quadrature_points_qnijkd = np.einsum(
            'qni...e, qed -> qni...d',
            dN_dxi_at_quadrature_points_qnijkd,
            jacobian_inv_per_quadrature_point,
        )  # (n_qp, n_nodes, I,J ,K, dir) * J

        # Sanity check: verify that shape_functions returned the right number of nodes
        # (total number of shape functions = product of all non-q axes of N)
        n_nodes = np.prod(N_at_quadrature_points_qnijk.shape[1:])
        assert n_nodes == np.prod(self.node_layout), (
            f'shape_functions returned {n_nodes} nodes but node_layout={self.node_layout} '
            f'implies {np.prod(self.node_layout)}; a future Q2/Q3 element must pass a matching node_layout.'
        )

        # --- Build B_grad_at_pixel_dqnijk : (dim, n_qp, n_np, *offsets) ---
        # Trailing axes are literal per-direction pixel offsets — see _unflatten_node_axis_to_stencil docstring
        # Legacy/alternative implementation kept for reference:
        # self.B_grad_at_pixel_dqnijk =dN_dxi_at_quadrature_points_qnijkd

        # dN_dx_at_quadrature_points_dqnijk=np.swapaxes(dN_dx_at_quadrature_points_qnijkd, -1, 0)

        # Move the last axis (d) to the front
        dN_dx_at_quadrature_points_dqnijk = np.moveaxis(dN_dx_at_quadrature_points_qnijkd, -1, 0)
        # Result: (d, q, n, i, j, k)
        self.B_grad_at_pixel_dqnijk = dN_dx_at_quadrature_points_dqnijk  # np.expand_dims(dN_dx_at_quadrature_points_dqnijk, axis=2)

        # unflatten_node_axis_to_stencil(
        #   dN_dx_at_quadrature_points, self.node_layout, n_leading_dim_axes=1)

        # --- Build N_at_quad_points_dqnijk : (1, n_qp, n_np, *offsets) ---
        # (the helper is no longer used; shape_functions already returns the stencil layout)
        # Helper produces (n_qp, 1, *node_layout) for n_leading_dim_axes=0. The leading size-1 axis
        # (nb_output_components=1) is added explicitly here, not by the helper, because N always has
        # # exactly one output component (unlike B/H), so this axis is not a "moved" physical-direction axis.
        # N = _unflatten_node_axis_to_stencil(
        # add dummy dimension in the beginning.
        self.N_at_quad_points_dqnijk = np.expand_dims(N_at_quadrature_points_qnijk, axis=0)  #

    def _compute_hessian_matrices(self,
                                  shape_functions,
                                  quadrature_points,
                                  jacobian_inv_per_quadrature_point):
        """
        Use AD to compute physical-space shape function Hessians at all quadrature
        points.

        The chain rule for a second derivative carries two terms:

            d2N/dx_d dx_e = sum_{a,b} (d2N/dxi_a dxi_b) (dxi_a/dx_d) (dxi_b/dx_e)
                          + sum_a     (dN/dxi_a) (d2 xi_a / dx_d dx_e)

        The second term vanishes iff the reference-to-physical map is affine.
        Every element in this library has a Jacobian that is constant over the
        pixel (`jacobian_of_pixel` is a single matrix, tiled across quadrature
        points), so the term is exactly zero -- not neglected.  This is asserted
        rather than assumed, so a future curved or non-affine element fails loudly
        instead of returning a silently wrong operator.

        Fills
        -----
        self.H_hess_at_pixel_deqnijk : shape (dim, dim, n_qp, n_np, *offsets)
            H[d, e, q, n, i, j, k] = d^2 N_{n,ijk} / dx_d dx_e at quadrature point q.

        Parameters
        ----------
        shape_functions, quadrature_points, jacobian_inv_per_quadrature_point
            Same as in ``_compute_element_matrices``.

        Raises
        ------
        NotImplementedError
            If the inverse Jacobian differs between quadrature points.

        Notes
        -----
        For Q1 elements every PURE second derivative is identically zero
        (d2N/dx_d^2 = 0), so only the dim*(dim-1)/2 mixed pairs carry information:
        1 pair in 2D, 3 in 3D.  For P1 triangles the whole array is zero, since
        linear shape functions have no curvature -- a HuHu regularization built on
        this operator does nothing on `linear_triangles` and
        `linear_triangles_tilled` by construction.
        """
        n_quadrature_points, dim = quadrature_points.shape
        jacobian_inv = np.asarray(jacobian_inv_per_quadrature_point)

        if not np.allclose(jacobian_inv, jacobian_inv[0]):
            raise NotImplementedError(
                'The Jacobian varies between quadrature points, so the '
                'reference-to-physical map is not affine and d2(xi)/dx2 != 0. '
                'The second chain-rule term must then be included; it is omitted '
                'here because every current element has a constant Jacobian.')

        # AD: shape_functions maps R^dim -> R^n_nodes,
        # jax.hessian gives d2N/dxi_a dxi_b with shape (n_nodes, dim, dim)
        d2N_dxi2_func = jax.hessian(shape_functions)

        d2N_dxi2_at_quadrature_points_qnab = []  # -> will become (n_qp, n_np, *offsets, dim, dim)

        # evaluate Hessian at each quadrature point
        for quadrature_point in quadrature_points:
            # quadrature points position  (xi, eta, ..)
            xi = jnp.array(quadrature_point)
            # Hessian of shape functions in quadrature point
            d2N_dxi2_at_quadrature_points_qnab.append(np.array(d2N_dxi2_func(xi)))

        # cast to numpy array
        d2N_dxi2_at_quadrature_points_qnab = np.array(
            d2N_dxi2_at_quadrature_points_qnab)

        # Transform parametric Hessians to physical Hessians:
        #   d2N/dx_d dx_e = sum_{a,b} (d2N/dxi_a dxi_b) J^{-1}[a,d] J^{-1}[b,e]
        # einsum axes: q=quad point, n=node, a,b=parametric dirs, d,e=physical dirs
        d2N_dx2_at_quadrature_points_qnijkab = np.einsum(
            'qni...ab, qad, qbe -> qni...de',
            d2N_dxi2_at_quadrature_points_qnab,
            jacobian_inv,
            jacobian_inv,
        )  # (n_qp, n_np, *offsets, dim, dim)

        # --- Build H_hess_at_pixel_deqnijk : (dim, dim, n_qp, n_np, *offsets) ---
        # Trailing axes are literal per-direction pixel offsets — see _unflatten_node_axis_to_stencil docstring
        d2N_dx2_at_quadrature_points_abqnijk = np.moveaxis(
            d2N_dx2_at_quadrature_points_qnijkab,
            (-2, -1),  # source axes: a and b (positions -2 and -1)
            (0, 1)  # destination axes: move to front
        )

        self.H_hess_at_pixel_deqnijk = d2N_dx2_at_quadrature_points_abqnijk

    def _compute_laplacian_matrices(self,
                                    shape_functions,
                                    quadrature_points,
                                    jacobian_inv_per_quadrature_point):
        """
        Use AD to compute physical-space shape function Laplacians at all
        quadrature points.

        The Laplacian is the trace of the physical Hessian:

            lap N = sum_d d2N/dx_d dx_d
                  = sum_{a,b} (d2N/dxi_a dxi_b) G[a,b]
                  + sum_a     (dN/dxi_a) (sum_d d2 xi_a / dx_d dx_d)

        with the inverse metric  G = J^{-1} J^{-T},  G[a,b] = sum_d J^{-1}[a,d] J^{-1}[b,d].

        The second term vanishes iff the reference-to-physical map is affine.
        Every element in this library has a Jacobian that is constant over the
        pixel (`jacobian_of_pixel` is a single matrix, tiled across quadrature
        points), so the term is exactly zero -- not neglected.  This is asserted
        rather than assumed, so a future curved or non-affine element fails loudly
        instead of returning a silently wrong operator.

        Fills
        -----
        self.L_laplace_at_pixel_eqnijk : shape (1, n_qp, n_np, *offsets)
            L[0, q, n, i, j, k] = lap N_{n,ijk} at quadrature point q; the leading
            size-1 axis is the single output component of the operator.

        Parameters
        ----------
        shape_functions, quadrature_points, jacobian_inv_per_quadrature_point
            Same as in ``_compute_element_matrices``.

        Raises
        ------
        NotImplementedError
            If the inverse Jacobian differs between quadrature points.

        Warns
        -----
        RuntimeWarning
            If the resulting Laplacian stencil is identically zero.

        Notes
        -----
        The zero cases are broader here than for the full Hessian.  For Q1 elements
        every PURE reference second derivative is identically zero
        (d2N/dxi_a^2 = 0), so only the off-diagonal metric entries can carry signal:

            lap N = sum_{a != b} (d2N/dxi_a dxi_b) G[a,b].

        On axis-aligned pixels J^{-1} is diagonal, so G is diagonal, so the
        Laplacian is EXACTLY ZERO everywhere -- unlike the Hessian, which keeps its
        dim*(dim-1)/2 mixed entries.  Only a sheared or rotated pixel
        (non-orthogonal rows of J^{-1}) yields a nonzero Q1 Laplacian.  For P1
        triangles it is zero regardless, since linear shape functions have no
        curvature.  A Laplacian-based regularization is therefore a no-op on the
        standard rectangular Q1 grid and on `linear_triangles` /
        `linear_triangles_tilled`; a warning is emitted so this is not discovered
        downstream as a penalty term that mysteriously does nothing.
        """
        n_quadrature_points, dim = quadrature_points.shape
        jacobian_inv = np.asarray(jacobian_inv_per_quadrature_point)
        if not np.allclose(jacobian_inv, jacobian_inv[0]):
            raise NotImplementedError(
                'The Jacobian varies between quadrature points, so the '
                'reference-to-physical map is not affine and d2(xi)/dx2 != 0. '
                'The second chain-rule term must then be included; it is omitted '
                'here because every current element has a constant Jacobian.')

        # AD: shape_functions maps R^dim -> R^n_nodes,
        # jax.hessian gives d2N/dxi_a dxi_b with shape (n_nodes, dim, dim)
        d2N_dxi2_func = jax.hessian(shape_functions)
        d2N_dxi2_at_quadrature_points_qnab = []  # -> (n_qp, n_np, *offsets, dim, dim)
        # evaluate Hessian at each quadrature point
        for quadrature_point in quadrature_points:
            # quadrature points position  (xi, eta, ..)
            xi = jnp.array(quadrature_point)
            # Hessian of shape functions in quadrature point
            d2N_dxi2_at_quadrature_points_qnab.append(np.array(d2N_dxi2_func(xi)))
        # cast to numpy array
        d2N_dxi2_at_quadrature_points_qnab = np.array(
            d2N_dxi2_at_quadrature_points_qnab)

        # Trace of the physical Hessian, taken inside the contraction (e -> d):
        #   lap N = sum_{a,b,d} (d2N/dxi_a dxi_b) J^{-1}[a,d] J^{-1}[b,d]
        # einsum axes: q=quad point, n=node, a,b=parametric dirs,
        #              d=physical dir (summed, not emitted)
        lapN_at_quadrature_points_qnijk = np.einsum(
            'qni...ab, qad, qbd -> qni...',
            d2N_dxi2_at_quadrature_points_qnab,
            jacobian_inv,
            jacobian_inv,
        )  # (n_qp, n_np, *offsets)
        # add the leading size-1 output-component axis -> (1, n_qp, n_np, *offsets)
        lapN_at_quadrature_points_iqnIJK = np.expand_dims(
            lapN_at_quadrature_points_qnijk, axis=(0))
        if np.allclose(lapN_at_quadrature_points_iqnIJK, 0.0):
            warnings.warn(
                'The discrete Laplacian operator is identically zero for this '
                'element/geometry combination, so any term built on it will have '
                'no effect. This is expected for P1 elements (no curvature) and '
                'for Q1 elements on axis-aligned pixels, where J^-1 is diagonal '
                'and the mixed reference derivatives are annihilated by the '
                'metric. Use the full Hessian operator if you need a nonzero '
                'second-derivative penalty.',
                RuntimeWarning, stacklevel=2)

        # Trailing axes are literal per-direction pixel offsets
        # -- see _unflatten_node_axis_to_stencil docstring
        self.L_laplace_at_pixel_eqnijk = lapN_at_quadrature_points_iqnIJK
    # -----------------------------------------------------------------------
    # Factory classmethods — one per element type
    # -----------------------------------------------------------------------

    @classmethod
    def linear_1d(cls, pixel_size):
        """2-node linear element. Reference element: [-1, 1]. One midpoint quadrature point.

        Shape functions N_0 = (1 - xi)/2 (node at pixel offset 0, x = 0) and
        N_1 = (1 + xi)/2 (node at offset +1, x = h). Mapping x = h/2 (xi + 1),
        so J = h/2. The gradient stencil is B = [-1/h, +1/h] (forward difference).

        Parameters
        ----------
        pixel_size : array-like, shape (1,)
            Pixel length h.

        Returns
        -------
        Element
            With n_qp = 1, n_np = 1, offsets (2,).
        """
        h = pixel_size[0]

        def shape_functions(xi):
            # returns (n_np=1, 2): [N at offset 0, N at offset +1]
            N_xi = jnp.array([(1.0 - xi[0]) / 2.0,
                              (1.0 + xi[0]) / 2.0])

            return jnp.expand_dims(N_xi, axis=0)

        # One quadrature point at the midpoint of [-1,1]
        quadrature_points = np.array([[0.0]])  # (1, 1) — parametric midpoint
        quadrature_weights = np.array([h])  # exact for linears

        # Reference [-1,1] -> physical [0,h] via x = h/2*(xi+1)
        quadrature_points_physical = np.array([[h / 2.0]])  # (1, 1)

        # J = h/2  =>  J^{-1} = 2/h
        jacobian_of_pixel = np.array([[h / 2.0]])
        jacobian_inv = np.array([[[2.0 / h]]])  # (1, 1, 1)

        return cls(shape_functions, quadrature_points, quadrature_weights,
                   jacobian_inv, pixel_size, quadrature_points_physical,
                   jacobian_of_pixel=jacobian_of_pixel)

    @classmethod
    def quadratic_1D(cls, pixel_size):
        """1D quadratic (3-node Lagrange) element with 2 unique nodal DOFs per pixel.
        Reference element: [-1,1]. 3-point Gauss quadrature.

        The element spans one pixel and has nodes at xi = -1 (pixel corner),
        xi = 0 (pixel midpoint) and xi = +1 (corner of the next pixel). Each
        pixel owns 2 DOFs: n_np = 0 -> its left corner node, n_np = 1 -> its
        midpoint node. Stencil layout of the shape functions (n_np, offset):

        * [0, 0] = xi (xi - 1)/2   (corner node of this pixel)
        * [0, 1] = xi (xi + 1)/2   (corner node of the next pixel)
        * [1, 0] = 1 - xi^2        (midpoint node of this pixel)
        * [1, 1] = 0               (midpoint of the next pixel does not touch this element)

        Parameters
        ----------
        pixel_size : array-like, shape (1,)
            Pixel length h_x (used as an array so that the Jacobian is (1, 1)).

        Returns
        -------
        Element
            With n_qp = 3, nb_nodes_per_pixel = 2, offsets (2,).
        """
        h_x = pixel_size
        ''' nodes order       n_np, i, j
        |                    |                   
        0,0 ____ 1,0 ___ 0,1 ____ 1,1 ___ 
        '''

        def shape_functions(xi):
            # 1D quadratic Lagrange factors on nodes at xi in {-1, 0, 1}
            # index 0 -> xi = -1, index 1 -> xi = 0, index 2 -> xi = +1
            N_xi = jnp.array([
                xi[0] * (xi[0] - 1.0) / 2.0,
                1.0 - xi[0] ** 2,
                xi[0] * (xi[0] + 1.0) / 2.0,
                xi[0] * 0
            ])
            # N_xi[3] is a dummy zero (identically 0 but kept differentiable/traceable).
            # reshape to (2,2): rows = n_np (corner, midpoint), columns = pixel offset (0, +1)
            basis_ni = jnp.array([
                [N_xi[0], N_xi[2]],
                [N_xi[1], N_xi[3]]
            ])

            return basis_ni

        # Reference [-1,1] -> physical [0,h_x]; with pixel_size of shape (1,) this is a (1, 1) matrix
        jacobian_of_pixel = np.array([h_x / 2])

        # 3-point Gauss-Legendre quadrature in reference [-1,1] (exact up to degree 5)
        gauss_coord = np.sqrt(3.0 / 5.0)
        gauss_1d_pts = np.array([-gauss_coord, 0.0, gauss_coord])
        gauss_1d_w = np.array([5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0])

        quadrature_points_qi = np.array([[xi] for xi in gauss_1d_pts])  # (3, 1) — parametric

        x0 = np.array([0])
        quadrature_points_physical = x0 + (quadrature_points_qi + 1.0) @ jacobian_of_pixel.T

        # Reference weights for the 3-point Gauss rule (sum = 2 = length of [-1,1])
        quadrature_weights_ref = np.array([w_x  for w_x in gauss_1d_w])  # (3,)

        # Scale reference weights by |J| to account for the mapping from parametric to physical space
        quadrature_weights_physical_q = quadrature_weights_ref * np.linalg.det(jacobian_of_pixel)

        jacobian_inv_single = np.linalg.inv(jacobian_of_pixel)
        jacobian_inv_qij = np.tile(jacobian_inv_single, (3, 1, 1))  # (3, 1, 1)

        return cls(shape_functions=shape_functions,
                   quadrature_points_qd=quadrature_points_qi,
                   quadrature_weights_physical_q=quadrature_weights_physical_q,
                   jacobian_inv_per_quadrature_point_qij=jacobian_inv_qij,
                   pixel_size=pixel_size,
                   quadrature_points_physical_qd=quadrature_points_physical,
                   jacobian_of_pixel=jacobian_of_pixel,
                   nb_nodes_per_pixel=2,
                   node_layout=(2,2))

    @classmethod
    def bilinear_quad(cls, pixel_size):
        """4-node bilinear quadrilateral. Reference element: [-1,1]^2. 2x2 Gauss quadrature.

        Shape functions N_{ij}(xi, eta) = (1 + s_i xi)/2 * (1 + s_j eta)/2 with
        s_0 = -1, s_1 = +1, i.e. tensor products of 1D linear hat functions. Node
        (i, j) is the pixel corner at offset (i, j), physical position
        (i h_x, j h_y). The pixel owns a single DOF (its lower-left corner), so
        n_np = 1 and the output shape is (1, 2, 2).

        Quadrature: 2x2 Gauss-Legendre points xi, eta = +-1/sqrt(3), reference
        weights 1, physical weights det J = h_x h_y / 4 each (sum = pixel area).
        Points are ordered with xi running fastest.

        Gradient stencil: B[d, q, 0, i, j] = dN_{ij}/dx_d at Gauss point q, with
        dN/dx = dN/dxi * 2/h_x and dN/dy = dN/deta * 2/h_y.

        Parameters
        ----------
        pixel_size : array-like, shape (2,)
            (h_x, h_y).

        Returns
        -------
        Element
            With n_qp = 4, n_np = 1, offsets (2, 2).
        """
        h_x, h_y = pixel_size

        def shape_functions(xi):
            signs = jnp.array([-1.0, 1.0])
            N_xi = (1.0 + signs * xi[0]) / 2.0  # (2,) — factors along xi
            N_eta = (1.0 + signs * xi[1]) / 2.0  # (2,) — factors along eta
            # Legacy (flat-node) implementation kept for reference:
            # Fortran-order ravel to match expected node ordering: (0,0), (1,0), (0,1), (1,1)
            # return jnp.outer(N_xi, N_eta)  # .ravel(order='F')  # (4,) in Fortran-order

            # outer(N_xi, N_eta)[i, j] = N_xi[i] * N_eta[j]; prepend the n_np axis -> (1, 2, 2)
            return jnp.expand_dims(jnp.outer(N_xi, N_eta), axis=0)

        # Reference [-1,1]^2 -> physical [0,h_x] x [0,h_y]
        jacobian_of_pixel = np.array([[h_x / 2, 0.],
                                      [0., h_y / 2]])
        # J = diag(h_x/2, h_y/2), constant at all quadrature points

        # quad coords in reference [-1,1]^2
        gauss_coord = 1.0 / np.sqrt(3)
        gauss_1d = np.array([-gauss_coord, gauss_coord])

        quadrature_points_qi = np.array([[xi, eta]
                                         for eta in gauss_1d
                                         for xi in gauss_1d])  # (4, 2) — parametric
        # Map quadrature points from [-1,1]^2 to physical element.
        # xi in [-1,1] -> (xi+1) in [0,2] -> J*(xi+1) in [0,h_x] x [0,h_y] -> shift by element origin x0
        x0 = np.array([0, 0])
        quadrature_points_physical = x0 + (quadrature_points_qi + 1.0) @ jacobian_of_pixel.T

        # Scale reference weights by |J| to account for the mapping from parametric to physical space
        # (2x2 Gauss weights are all 1 on [-1,1]^2)
        quadrature_weights = np.full(4, 1.)
        quadrature_weights_physical_q = quadrature_weights * np.linalg.det(jacobian_of_pixel)

        jacobian_inv_single = np.linalg.inv(jacobian_of_pixel)
        jacobian_inv_qij = np.tile(jacobian_inv_single, (4, 1, 1))  # (4, 2, 2)

        return cls(shape_functions=shape_functions,
                   quadrature_points_qd=quadrature_points_qi,
                   quadrature_weights_physical_q=quadrature_weights_physical_q,
                   jacobian_inv_per_quadrature_point_qij=jacobian_inv_qij,
                   pixel_size=pixel_size,
                   quadrature_points_physical_qd=quadrature_points_physical,
                   jacobian_of_pixel=jacobian_of_pixel,
                   node_layout=(1, 2, 2))

    @classmethod
    def biquadratic_quad(cls, pixel_size, quadrature='gauss'):
        """9-node biquadratic quadrilateral (Q9). Reference element: [-1,1]^2. 3x3 Gauss or Gauss-Lobatto quadrature.

        Shape functions are tensor products of the 1D quadratic Lagrange
        polynomials on nodes xi in {-1, 0, +1}:
        L_0 = xi (xi - 1)/2, L_1 = 1 - xi^2, L_2 = xi (xi + 1)/2.

        Each pixel owns 4 unique DOFs (nb_nodes_per_pixel = 4):

        * n_np = 0 : lower-left corner node            (xi, eta) = (-1, -1)
        * n_np = 1 : midpoint of the bottom edge       (0, -1)
        * n_np = 2 : midpoint of the left edge         (-1, 0)
        * n_np = 3 : pixel centre node                 (0, 0)

        The 9 element nodes are then the DOFs (n_np, i, j) of the pixels at
        offsets (i, j) in {0, 1}^2; the 7 slots of the (4, 2, 2) stencil that do
        not touch this element (e.g. the centre of the neighbouring pixel) are
        filled with an identically zero dummy factor. See the ASCII sketch and
        the MAPPING table below.

        Quadrature, multiplied by det J = h_x h_y / 4:

        * ``'gauss'`` (default): 3x3 Gauss-Legendre, points 0, +-sqrt(3/5), weights 8/9, 5/9;
          exact for polynomials up to degree 5 in each direction.
        * ``'lobatto'``: 3x3 Gauss-Lobatto-Legendre, points 0, +-1 (the 9 element nodes),
          weights 4/3, 1/3; exact up to degree 3 in each direction. The points on the
          element edges and corners are shared with the neighbouring elements (each
          element evaluates its own gradient there).

        Parameters
        ----------
        pixel_size : array-like, shape (2,)
            (h_x, h_y).
        quadrature : {'gauss', 'lobatto'}
            3x3 Gauss-Legendre or Gauss-Lobatto-Legendre rule (same point order:
            xi fastest, then eta).

        Returns
        -------
        Element
            With n_qp = 9, nb_nodes_per_pixel = 4, offsets (2, 2).
        """
        h_x, h_y = pixel_size
        ''' nodes order       n_np, i, j
        |                    |                       
        |                    |                       
        2,0,1      3,0,1     2,1,1      3,1,1       
        |                    |                       
        |                    |                      
        0,0,1 ____ 1,0,1 ___ 0,1,1 ____ 1,1,1 ___     
        |                    |                    
        |                    |                    
        2,0,0      3,0,0     2,1,0      3,1,0     
        |                    |                   
        |                    |                   
        0,0,0 ____ 1,0,0 ___ 0,1,0 ____ 1,1,0 ___ 
        '''
        # so it may be easier to define basiss with shape (4x4) but the we need to reshape it
        # columns: a, b, n_np, local_i, local_j  (source idx..., target idx...)
        # a, b index the 1D factor along xi / eta: 0 -> node at -1, 1 -> node at 0,
        # 2 -> node at +1, 3 -> dummy zero factor. E.g. row [2, 0, 0, 1, 0]: the
        # corner node (xi, eta) = (+1, -1) is DOF n_np=0 of the pixel at offset (1, 0).
        MAPPING = np.array([
            [0, 0, 0, 0, 0], [1, 0, 1, 0, 0], [2, 0, 0, 1, 0], [3, 0, 1, 1, 0],
            [0, 1, 2, 0, 0], [1, 1, 3, 0, 0], [2, 1, 2, 1, 0], [3, 1, 3, 1, 0],
            [0, 2, 0, 0, 1], [1, 2, 1, 0, 1], [2, 2, 0, 1, 1], [3, 2, 1, 1, 1],
            [0, 3, 2, 0, 1], [1, 3, 3, 0, 1], [2, 3, 2, 1, 1], [3, 3, 3, 1, 1],
        ])

        def make_gather(mapping, n_src_dims, target_shape):
            """Build gather-index arrays from an (source..., target...) table.
            One vectorized scatter — no python loop, works for any dim counts.

            Parameters
            ----------
            mapping : ndarray of int, shape (n_rows, n_src_dims + len(target_shape))
                Each row is (source multi-index..., target multi-index...).
            n_src_dims : int
                Number of leading columns forming the source index.
            target_shape : tuple of int
                Shape of the gathered output array.

            Returns
            -------
            list of jnp.ndarray, length n_src_dims, each of shape target_shape
                ``source[tuple(result)]`` yields an array of shape target_shape with
                ``out[tgt] = source[src]`` for every row. Target slots not listed in
                ``mapping`` gather source index 0 in every dimension.
            """
            src, tgt = mapping[:, :n_src_dims], mapping[:, n_src_dims:]
            gather = np.zeros(target_shape + (n_src_dims,), dtype=int)
            gather[tuple(tgt.T)] = src
            return [jnp.array(gather[..., d]) for d in range(n_src_dims)]

        GATHER_A, GATHER_B = make_gather(MAPPING, n_src_dims=2, target_shape=(4, 2, 2))

        # while
        def shape_functions(xi):
            # 1D quadratic Lagrange factors on nodes at xi in {-1, 0, 1}
            # index 0 -> xi = -1, index 1 -> xi = 0, index 2 -> xi = +1
            N_xi = jnp.array([
                xi[0] * (xi[0] - 1.0) / 2.0,
                1.0 - xi[0] ** 2,
                xi[0] * (xi[0] + 1.0) / 2.0,
                xi[0] * 0
            ])
            N_eta = jnp.array([
                xi[1] * (xi[1] - 1.0) / 2.0,
                1.0 - xi[1] ** 2,
                xi[1] * (xi[1] + 1.0) / 2.0,
                xi[1] * 0
            ])

            basis_IJ = jnp.outer(N_xi, N_eta)  # (4, 4), axes (a=xi_idx, b=eta_idx)
            # Legacy/alternative implementation kept for reference:
            # reshaped = basis_IJ.reshape(2, 2, 2, 2)  # (local_i, p, local_j, q)
            # basis_nij = jnp.transpose(reshaped, (3, 1, 0, 2)).reshape(4, 2, 2)  # (n_np, local_i, local_j)
            basis_nij = basis_IJ[GATHER_A, GATHER_B]  # (4, 2, 2), via the mapping table

            return basis_nij

        # Reference [-1,1]^2 -> physical [0,h_x] x [0,h_y]
        jacobian_of_pixel = np.array([[h_x / 2, 0.],
                                      [0., h_y / 2]])

        if quadrature == 'gauss':      # 3x3 Gauss-Legendre in [-1,1]^2 (exact up to degree 5 per direction)
            gauss_coord = np.sqrt(3.0 / 5.0)
            gauss_1d_w = np.array([5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0])
        elif quadrature == 'lobatto':  # 3x3 Gauss-Lobatto-Legendre: points at the nodes (exact up to degree 3)
            gauss_coord = 1.0
            gauss_1d_w = np.array([1.0 / 3.0, 4.0 / 3.0, 1.0 / 3.0])
        else:
            raise ValueError(f"quadrature must be 'gauss' or 'lobatto', not {quadrature!r}")
        gauss_1d_pts = np.array([-gauss_coord, 0.0, gauss_coord])

        quadrature_points_qi = np.array([[xi, eta]
                                         for eta in gauss_1d_pts
                                         for xi in gauss_1d_pts])  # (9, 2) — parametric

        x0 = np.array([0, 0])
        quadrature_points_physical = x0 + (quadrature_points_qi + 1.0) @ jacobian_of_pixel.T

        # Reference weights for tensor-product 3x3 Gauss rule
        quadrature_weights_ref = np.array([w_x * w_y
                                           for w_y in gauss_1d_w
                                           for w_x in gauss_1d_w])  # (9,)

        # Scale reference weights by |J| to account for the mapping from parametric to physical space
        quadrature_weights_physical_q = quadrature_weights_ref * np.linalg.det(jacobian_of_pixel)

        jacobian_inv_single = np.linalg.inv(jacobian_of_pixel)
        jacobian_inv_qij = np.tile(jacobian_inv_single, (9, 1, 1))  # (9, 2, 2)

        return cls(shape_functions=shape_functions,
                   quadrature_points_qd=quadrature_points_qi,
                   quadrature_weights_physical_q=quadrature_weights_physical_q,
                   jacobian_inv_per_quadrature_point_qij=jacobian_inv_qij,
                   pixel_size=pixel_size,
                   quadrature_points_physical_qd=quadrature_points_physical,
                   jacobian_of_pixel=jacobian_of_pixel,
                   nb_nodes_per_pixel=4,
                   node_layout=(4, 2, 2))

    @classmethod
    def trilinear_hex(cls, pixel_size):
        """8-node trilinear hexahedron. Reference element: [-1,1]^3. 2x2x2 Gauss quadrature.

        3D analogue of :meth:`bilinear_quad`: N_{ijk} = product of 1D hat
        functions (1 + s xi)/2, node (i, j, k) = voxel corner at offset (i, j, k),
        one DOF per voxel (n_np = 1, output shape (1, 2, 2, 2)). Gauss points at
        +-1/sqrt(3) (xi fastest), physical weights h_x h_y h_z / 8 each.

        Parameters
        ----------
        pixel_size : array-like, shape (3,)
            (h_x, h_y, h_z).

        Returns
        -------
        Element
            With n_qp = 8, n_np = 1, offsets (2, 2, 2).
        """
        h_x, h_y, h_z = pixel_size

        def shape_functions(xi):
            signs = jnp.array([-1.0, 1.0])
            N_xi = (1.0 + signs * xi[0]) / 2.0  # (2,)
            N_eta = (1.0 + signs * xi[1]) / 2.0  # (2,)
            N_zeta = (1.0 + signs * xi[2]) / 2.0  # (2,)

            return jnp.expand_dims(
                jnp.einsum('i,j,k->ijk', N_xi, N_eta, N_zeta),
                axis=0
            )

        gauss_coord = 1.0 / np.sqrt(3)
        gauss_1d = np.array([-gauss_coord, gauss_coord])

        quadrature_points = np.array([[xi, eta, zeta]
                                      for zeta in gauss_1d
                                      for eta in gauss_1d
                                      for xi in gauss_1d])  # (8, 3) — parametric
        quadrature_weights = np.full(8, h_x * h_y * h_z / 8.0)

        # Reference [-1,1]^3 -> physical [0,h]^3 via x = h/2*(xi+1)
        quadrature_points_physical = (quadrature_points + 1.0) / 2.0 * np.array([h_x, h_y, h_z])  # (8, 3)

        # J = diag(h_x/2, h_y/2, h_z/2), constant across all quadrature points
        jacobian_of_pixel = np.diag([h_x / 2.0, h_y / 2.0, h_z / 2.0])
        jacobian_inv_single = np.diag([2.0 / h_x, 2.0 / h_y, 2.0 / h_z])
        jacobian_inv = np.tile(jacobian_inv_single, (8, 1, 1))  # (8, 3, 3)

        return cls(shape_functions, quadrature_points, quadrature_weights,
                   jacobian_inv, pixel_size, quadrature_points_physical,
                   jacobian_of_pixel=jacobian_of_pixel)

    @classmethod
    def trilinear_hex_1Q(cls, pixel_size):
        """8-node trilinear hexahedron with single Gauss point (1Q) at center.
        Reference element: [-1,1]^3. Quadrature point at (0, 0, 0).

        Same shape functions as :meth:`trilinear_hex` but under-integrated with a
        single point of weight h_x h_y h_z. Note that one-point integration of
        the Q1 stiffness is rank deficient (hourglass modes); the gradient at the
        centre is the average of the voxel's finite differences.

        Parameters
        ----------
        pixel_size : array-like, shape (3,)
            (h_x, h_y, h_z).

        Returns
        -------
        Element
            With n_qp = 1, n_np = 1, offsets (2, 2, 2).
        """
        h_x, h_y, h_z = pixel_size

        def shape_functions(xi):
            signs = jnp.array([-1.0, 1.0])
            N_xi = (1.0 + signs * xi[0]) / 2.0  # (2,)
            N_eta = (1.0 + signs * xi[1]) / 2.0  # (2,)
            N_zeta = (1.0 + signs * xi[2]) / 2.0  # (2,)
            return jnp.expand_dims(
                jnp.einsum('i,j,k->ijk', N_xi, N_eta, N_zeta),
                axis=0
            )

        # Single quadrature point at center of reference element
        quadrature_points = np.array([[0.0, 0.0, 0.0]])  # (1, 3)
        quadrature_weights = np.array([h_x * h_y * h_z])  # (1,)

        # Physical coordinates of centroid
        quadrature_points_physical = np.array([[h_x / 2.0, h_y / 2.0, h_z / 2.0]])  # (1, 3)

        # J = diag(h_x/2, h_y/2, h_z/2), constant
        jacobian_of_pixel = np.diag([h_x / 2.0, h_y / 2.0, h_z / 2.0])
        jacobian_inv_single = np.diag([2.0 / h_x, 2.0 / h_y, 2.0 / h_z])
        jacobian_inv = jacobian_inv_single[np.newaxis, :, :]  # (1, 3, 3)

        return cls(shape_functions, quadrature_points, quadrature_weights,
                   jacobian_inv, pixel_size, quadrature_points_physical,
                   jacobian_of_pixel=jacobian_of_pixel)

    @classmethod
    def linear_triangle(cls, pixel_size):
        """
        Two linear triangles per pixel (pixel split along the diagonal).

        Reference element: standard simplex xi>=0, eta>=0, xi+eta<=1,
        with the SAME parametric space [0,1]^2 used for the entire pixel.
        The physical mapping is simply x = h_x*xi, y = h_y*eta for both triangles,
        so J = diag(h_x, h_y) and J^{-1} = diag(1/h_x, 1/h_y) at both quadrature points.

        Shape functions are piecewise, switching on the diagonal xi+eta=1.
        jnp.where evaluates both branches but quadrature points are interior
        so the "wrong" branch gradient is discarded safely.

        Node ordering matches pixel corners: (0,0), (1,0), (0,1), (1,1).
        Lower triangle uses nodes (0,0), (1,0), (0,1).
        Upper triangle uses nodes (1,0), (0,1), (1,1).

        Shape functions (barycentric coordinates):
        lower: N_00 = 1 - xi - eta, N_10 = xi, N_01 = eta;
        upper: N_01 = 1 - xi, N_10 = 1 - eta, N_11 = xi + eta - 1.
        The gradient is constant on each triangle, so one centroid point per
        triangle (weight 1/2 * det J) integrates the stiffness exactly.

        Parameters
        ----------
        pixel_size : array-like, shape (2,)
            (h_x, h_y).

        Returns
        -------
        Element
            With n_qp = 2 (q = 0 lower, q = 1 upper triangle), n_np = 1,
            offsets (2, 2).
        """
        h_x, h_y = pixel_size

        def shape_functions(xi):
            N_lower = jnp.array([[1.0 - xi[0] - xi[1], xi[1]],  # nodes (0,0), (0,1)
                                 [xi[0], 0.0]])  # nodes (1,0), (1,1)

            N_upper = jnp.array([[0.0, 1.0 - xi[0]],  # nodes (0,0), (0,1)
                                 [1.0 - xi[1], xi[0] + xi[1] - 1.0]])  # nodes (1,0), (1,1)
            # Expand dimension to fit the  requared shape n_n, I,J,K
            N_lower = jnp.expand_dims(N_lower, axis=0)
            N_upper = jnp.expand_dims(N_upper, axis=0)
            return jnp.where(xi[1] < 1.0 - xi[0], N_lower, N_upper)

        # Physical mapping: x = h_x*xi, y = h_y*eta  (NOT the [-1,1] formula)
        # Reference [0,1]^2 -> physical [0,h_x] x [0,h_y]
        jacobian_of_pixel = np.array([[h_x, 0.],
                                      [0., h_y]])

        # One quadrature point per triangle (centroid of the reference simplex)
        quadrature_points_qi = np.array([[1.0 / 3.0, 1.0 / 3.0],  # lower triangle centroid
                                         [2.0 / 3.0, 2.0 / 3.0]])  # upper triangle centroid (in shared [0,1]^2 space)
        # Map quadrature points from [0,1]^2 to physical element.
        x0 = np.array([0, 0])
        quadrature_points_physical_qi = x0 + (
            quadrature_points_qi) @ jacobian_of_pixel.T  # J = diag(h_x, h_y), constant at all quadrature points

        # Scale reference weights by |J| to account for the mapping from parametric to physical space
        # (1/2 = area of each reference triangle)
        quadrature_weights_q = np.array([1 / 2, 1 / 2])
        quadrature_weights_physical_q = quadrature_weights_q * np.linalg.det(jacobian_of_pixel)

        # J = diag(h_x, h_y) is the SAME for both triangles since they share parametric space
        # J^{-1} = diag(1/h_x, 1/h_y)
        jacobian_inv_single = np.linalg.inv(jacobian_of_pixel)
        jacobian_inv = np.tile(jacobian_inv_single, (2, 1, 1))  # (2, 2, 2)

        return cls(shape_functions=shape_functions,
                   quadrature_points_qd=quadrature_points_qi,
                   quadrature_weights_physical_q=quadrature_weights_physical_q,
                   jacobian_inv_per_quadrature_point_qij=jacobian_inv,
                   pixel_size=pixel_size,
                   quadrature_points_physical_qd=quadrature_points_physical_qi,
                   jacobian_of_pixel=jacobian_of_pixel)

    @classmethod
    def linear_triangle_tilled(cls, pixel_size):
        """
        Two linear triangles per pixel with a sheared (60-degree) tiling.

        Reference element: standard simplex xi>=0, eta>=0, xi+eta<=1,
        same [0,1]^2 parametric space shared by both triangles.

        Physical mapping includes an x-shear so rows of pixels interlock:
            x = h_x*xi + (h_x/2)*eta
            y = h_y*eta
        Node physical coordinates (pixel corners under the sheared mapping):
            node (0,0) -> (0,         0   )
            node (1,0) -> (h_x,       0   )
            node (0,1) -> (h_x/2,     h_y )
            node (1,1) -> (3*h_x/2,   h_y )

        Shape functions are identical to linear_triangle in parametric space;
        the shear is entirely captured by the Jacobian.

        With this shear the lower triangle (0,0)-(h_x,0)-(h_x/2,h_y) is
        equilateral when h_y = sqrt(3)/2 h_x, giving a regular triangular
        (hexagonal-lattice) mesh on a periodic sheared cell.

        Parameters
        ----------
        pixel_size : array-like, shape (2,)
            (h_x, h_y).

        Returns
        -------
        Element
            With n_qp = 2 (lower, upper triangle), n_np = 1, offsets (2, 2),
            J = [[h_x, h_x/2], [0, h_y]].
        """
        h_x, h_y = pixel_size
        x_shear = h_x / 2.0  # x-offset per unit eta (half pixel width)

        def shape_functions(xi):
            N_lower = jnp.array([[1.0 - xi[0] - xi[1], xi[1]],  # nodes (0,0), (0,1)
                                 [xi[0], 0.0]])  # nodes (1,0), (1,1)

            N_upper = jnp.array([[0.0, 1.0 - xi[0]],  # nodes (0,0), (0,1)
                                 [1.0 - xi[1], xi[0] + xi[1] - 1.0]])  # nodes (1,0), (1,1)
            # Expand dimension to fit the  requared shape n_n, I,J,K
            N_lower = jnp.expand_dims(N_lower, axis=0)
            N_upper = jnp.expand_dims(N_upper, axis=0)
            return jnp.where(xi[1] < 1.0 - xi[0], N_lower, N_upper)

        # Physical mapping: x = h_x*xi + x_shear*eta, y = h_y*eta  (NOT the [-1,1] formula)
        # Reference [0,1]^2 -> physical parallelogram spanned by (h_x, 0) and (h_x/2, h_y)
        jacobian_of_pixel = np.array([[h_x, x_shear],
                                      [0., h_y]])

        # One quadrature point per triangle (centroid of the reference simplex)
        quadrature_points_qi = np.array([[1.0 / 3.0, 1.0 / 3.0],  # lower triangle centroid
                                         [2.0 / 3.0, 2.0 / 3.0]])  # upper triangle centroid

        # Map quadrature points from [0,1]^2 to physical element: x_j = J_ji xi_i (i.e. x = J @ xi).
        x0 = np.array([0, 0])
        # Legacy/alternative implementation kept for reference (note: xi @ J equals J^T @ xi, wrong for the non-symmetric sheared J):
        # quadrature_points_physical_qi = x0 + (
        #     quadrature_points_qi) @ jacobian_of_pixel   #   constant at all quadrature points
        quadrature_points_physical_qi = np.einsum('qi,ji->qj', quadrature_points_qi, jacobian_of_pixel)

        # Scale reference weights by |J| to account for the mapping from parametric to physical space
        quadrature_weights_q = np.array([1 / 2, 1 / 2])
        quadrature_weights_physical_q = quadrature_weights_q * np.linalg.det(jacobian_of_pixel)

        # Sheared Jacobian J = [[h_x, x_shear], [0, h_y]] — constant for both triangles
        jacobian_inv_pixel = np.linalg.inv(jacobian_of_pixel)
        jacobian_inv = np.tile(jacobian_inv_pixel, (2, 1, 1))  # (2, 2, 2) — same at both quadrature points

        return cls(shape_functions=shape_functions,
                   quadrature_points_qd=quadrature_points_qi,
                   quadrature_weights_physical_q=quadrature_weights_physical_q,
                   jacobian_inv_per_quadrature_point_qij=jacobian_inv,
                   pixel_size=pixel_size,
                   quadrature_points_physical_qd=quadrature_points_physical_qi,
                   jacobian_of_pixel=jacobian_of_pixel)
