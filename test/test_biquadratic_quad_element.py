import sys
import numpy as np
import pytest

sys.path.append('..')

from muFFTTO.discretization_library import Element, _ELEMENT_FACTORIES


class DummyDomain:
    """Mock domain object with pixel_size attribute."""

    def __init__(self, pixel_size):
        self.pixel_size = pixel_size


class TestBiquadraticQuadElement:
    """Unit tests for the 9-node biquadratic quadrilateral (Q9) element."""

    @pytest.fixture
    def non_square_pixel_size(self):
        return [0.7, 1.3]

    @pytest.fixture(params=['gauss', 'lobatto'])
    def q9_element(self, request, non_square_pixel_size):
        return Element.biquadratic_quad(pixel_size=non_square_pixel_size, quadrature=request.param)

    def test_shapes(self, q9_element):
        """Test node_layout and tensor shapes for N, B_grad, and H_hess."""
        elem = q9_element
        assert elem.node_layout == (4, 2, 2)
        assert elem.dim == 2
        # N: (1, n_qp, 4, 2, 2) where n_qp = 9
        assert elem.N_at_quad_points_dqnijk.shape == (1, 9, 4, 2, 2)
        # B: (dim, n_qp, 1, 3, 3)
        assert elem.B_grad_at_pixel_dqnijk.shape == (2, 9, 4, 2, 2)
        # H: (dim, dim, n_qp, 1, 3, 3)
        assert elem.H_hess_at_pixel_deqnijk.shape == (2, 2, 9, 4, 2, 2)

    def test_quadrature(self, q9_element, non_square_pixel_size):
        """Test that 3x3 Gauss quadrature points and weights integrate area correctly."""
        elem = q9_element
        hx, hy = non_square_pixel_size

        assert elem.quadrature_weights.shape == (9,)
        assert elem.quad_points_coord_parametric.shape == (2, 9)
        assert elem.quad_points_coord_physical.shape == (2, 9)

        # Sum of physical weights must equal the pixel area hx * hy
        expected_area = hx * hy
        assert np.isclose(np.sum(elem.quadrature_weights), expected_area, rtol=1e-14, atol=1e-14)

        # Physical coordinates of quadrature points must lie within [0, hx] x [0, hy]
        x_qp = elem.quad_points_coord_physical[0]
        y_qp = elem.quad_points_coord_physical[1]
        assert np.all((x_qp >= 0.0) & (x_qp <= hx))
        assert np.all((y_qp >= 0.0) & (y_qp <= hy))

    def test_kronecker_delta_property(self, q9_element):
        """Test shape_functions(xi_node_j)[node_i] == delta_{ij} on reference element."""
        elem = q9_element
        # Reference coordinates for nodes at {-1, 0, 1} x {-1, 0, 1} in Fortran order
        nodes_1d = [-1.0, -0.5, 0.0, 0.5, 1.0]
        ref_nodes = np.array([[xi, eta] for eta in nodes_1d for xi in nodes_1d])  # (9, 2)

        for j, node_coord in enumerate(ref_nodes):
            eval_matrix = np.array(elem.shape_functions(node_coord))

            assert np.allclose(np.sum(eval_matrix), 1, atol=1e-15), \
                f"Kronecker delta property failed: max error = {np.max(np.abs(np.sum(eval_matrix) - 1))}"

    def test_partition_of_unity(self, q9_element):
        """Test sum of N over nodes is 1, and sum of derivatives over nodes is 0."""
        elem = q9_element

        # N sums to 1 over node axes at all quad points # locked for 2D
        sum_N = np.sum(elem.N_at_quad_points_dqnijk, axis=(-3, -2, -1))  # (1, 9, 1)
        assert np.allclose(sum_N, 1.0, atol=1e-14), "Partition of unity for N violated"

        # B_grad sums to 0 over node axes (derivative of constant field is 0)
        sum_B = np.sum(elem.B_grad_at_pixel_dqnijk, axis=(-3, -2, -1))  # (2, 9, 1)
        assert np.allclose(sum_B, 0.0, atol=1e-14), "Partition of unity derivative (B_grad) violated"

        # H_hess sums to 0 over node axes (second derivative of constant field is 0)
        sum_H = np.sum(elem.H_hess_at_pixel_deqnijk, axis=(-3, -2, -1))  # (2, 2, 9, 1)
        assert np.allclose(sum_H, 0.0, atol=1e-14), "Partition of unity second derivative (H_hess) violated"

    def test_exact_recovery_of_full_biquadratic_field(self, q9_element, non_square_pixel_size):
        """
        Test that Q9 basis exactly interpolates and differentiates a full biquadratic polynomial:
        u(x, y) = a + b*x + c*y + d*x*y + e*x^2 + f*y^2 + g*x^2*y + h*x*y^2 + k*x^2*y^2
        """
        elem = q9_element
        hx, hy = non_square_pixel_size

        # Polynomial coefficients spanning full tensor-product quadratic space
        a, b, c = 1.2, -2.3, 3.4
        d, e, f = 0.5, -1.1, 2.2
        g, h, k = 0.7, -0.9, 1.5

        def u_poly(x, y):
            return (a + b * x + c * y + d * x * y +
                    e * x ** 2 + f * y ** 2 +
                    g * (x ** 2) * y + h * x * (y ** 2) +
                    k * (x ** 2) * (y ** 2))

        def grad_u_poly(x, y):
            du_dx = (b + d * y + 2.0 * e * x +
                     2.0 * g * x * y + h * y ** 2 +
                     2.0 * k * x * (y ** 2))
            du_dy = (c + d * x + 2.0 * f * y +
                     g * x ** 2 + 2.0 * h * x * y +
                     2.0 * k * (x ** 2) * y)
            return np.array([du_dx, du_dy])

        def hess_u_poly(x, y):
            d2u_dx2 = 2.0 * e + 2.0 * g * y + 2.0 * k * (y ** 2)
            d2u_dy2 = 2.0 * f + 2.0 * h * x + 2.0 * k * (x ** 2)
            d2u_dxdy = d + 2.0 * g * x + 2.0 * h * y + 4.0 * k * x * y
            return np.array([
                [d2u_dx2, d2u_dxdy],
                [d2u_dxdy, d2u_dy2]
            ])

        # Evaluate polynomial at physical node coordinates
        # In multi-index [i, j]: x = i * hx / 2, y = j * hy / 2 for i,j in {0, 1, 2}
        x_nodes = np.array([0.0, hx / 2.0, hx])
        y_nodes = np.array([0.0, hy / 2.0, hy])
        X, Y = np.meshgrid(x_nodes, y_nodes, indexing='ij')  # shape (3, 3)

        u_nodes = u_poly(X, Y)
        u_nodes_nij = np.zeros(elem.node_layout)
        u_nodes_nij[0, 0, 0] = u_nodes[0, 0]
        u_nodes_nij[1, 0, 0] = u_nodes[1, 0]
        u_nodes_nij[2, 0, 0] = u_nodes[0, 1]
        u_nodes_nij[3, 0, 0] = u_nodes[1, 1]

        u_nodes_nij[0, 1, 0] = u_nodes[2, 0]
        u_nodes_nij[1, 1, 0] = 0
        u_nodes_nij[2, 1, 0] =u_nodes[2, 1]
        u_nodes_nij[3, 1, 0] = 0

        u_nodes_nij[0, 0, 1] = u_nodes[0, 2]
        u_nodes_nij[1, 0, 1] = u_nodes[1, 2]
        u_nodes_nij[2, 0, 1] = 0
        u_nodes_nij[3, 0, 1] = 0

        u_nodes_nij[0, 1, 1] = u_nodes[2, 2]
        u_nodes_nij[1, 1, 1] = 0
        u_nodes_nij[2, 1, 1] = 0
        u_nodes_nij[3, 1, 1] = 0
        # Quadrature points physical coordinates
        xq = elem.quad_points_coord_physical[0]
        yq = elem.quad_points_coord_physical[1]

        # 1. Check field interpolation: N . u_nodes
        u_interp = np.einsum('aqnij,nij->aq', elem.N_at_quad_points_dqnijk, u_nodes_nij)
        u_exact = u_poly(xq, yq)
        assert np.allclose(u_interp, u_exact, rtol=1e-12, atol=1e-14), \
            f"Field interpolation error: max err = {np.max(np.abs(u_interp - u_exact))}"

        # 2. Check gradient computation: B . u_nodes
        grad_u_interp = np.einsum('dqnij,nij->dq', elem.B_grad_at_pixel_dqnijk, u_nodes_nij)
        grad_u_exact = grad_u_poly(xq, yq)
        assert np.allclose(grad_u_interp, grad_u_exact, rtol=1e-12, atol=1e-14), \
            f"Gradient computation error: max err = {np.max(np.abs(grad_u_interp - grad_u_exact))}"

        # 3. Check Hessian computation: H . u_nodes
        hess_u_interp = np.einsum('deqnij,nij->deq', elem.H_hess_at_pixel_deqnijk, u_nodes_nij)
        hess_u_exact = hess_u_poly(xq, yq)
        assert np.allclose(hess_u_interp, hess_u_exact, rtol=1e-12, atol=1e-14), \
            f"Hessian computation error: max err = {np.max(np.abs(hess_u_interp - hess_u_exact))}"



    def test_element_factory_registration(self, non_square_pixel_size):
        """Test that biquadratic_rectangle is registered in _ELEMENT_FACTORIES."""
        assert 'biquadratic_rectangle' in _ELEMENT_FACTORIES

        domain_mock = DummyDomain(pixel_size=non_square_pixel_size)
        element = _ELEMENT_FACTORIES['biquadratic_rectangle'](domain_mock)

        assert isinstance(element, Element)
        assert element.node_layout == ( 4, 2, 2)
        assert element.B_grad_at_pixel_dqnijk.shape == (2, 9, 4, 2, 2)

    def test_lobatto_registration(self, non_square_pixel_size):
        """'biquadratic_rectangle_lobatto' is the same Q9 element with the Gauss-Lobatto rule."""
        domain_mock = DummyDomain(pixel_size=non_square_pixel_size)
        gauss = _ELEMENT_FACTORIES['biquadratic_rectangle'](domain_mock)
        lobatto = _ELEMENT_FACTORIES['biquadratic_rectangle_lobatto'](domain_mock)
        assert lobatto.node_layout == gauss.node_layout
        assert lobatto.B_grad_at_pixel_dqnijk.shape == gauss.B_grad_at_pixel_dqnijk.shape
        with pytest.raises(ValueError):
            Element.biquadratic_quad(pixel_size=non_square_pixel_size, quadrature='simpson')

    def test_lobatto_points_are_the_nodes(self, non_square_pixel_size):
        """Gauss-Lobatto: points (xi, eta) in {-1, 0, 1}^2 (xi fastest), weights (1/3, 4/3, 1/3)^2 h_x h_y / 4."""
        hx, hy = non_square_pixel_size
        elem = Element.biquadratic_quad(pixel_size=non_square_pixel_size, quadrature='lobatto')
        pts_1d = np.array([-1.0, 0.0, 1.0])
        expected = np.array([[xi, eta] for eta in pts_1d for xi in pts_1d]).T
        assert np.allclose(elem.quad_points_coord_parametric, expected, atol=1e-15)
        w_1d = np.array([1.0, 4.0, 1.0]) / 3.0
        assert np.allclose(elem.quadrature_weights, np.outer(w_1d, w_1d).ravel() * hx * hy / 4, rtol=1e-14)

    @pytest.mark.parametrize('quadrature, exact_degree', [('gauss', 5), ('lobatto', 3)])
    def test_polynomial_exactness(self, non_square_pixel_size, quadrature, exact_degree):
        """3-point rules: Gauss is exact up to degree 5 per direction, Gauss-Lobatto up to degree 3 (and not 4)."""
        hx, hy = non_square_pixel_size
        elem = Element.biquadratic_quad(pixel_size=non_square_pixel_size, quadrature=quadrature)
        x, y = elem.quad_points_coord_physical
        w = elem.quadrature_weights
        for a in range(exact_degree + 2):
            for b in range(exact_degree + 2):
                exact = hx ** (a + 1) / (a + 1) * hy ** (b + 1) / (b + 1)
                quad = np.sum(w * x ** a * y ** b)
                if max(a, b) <= exact_degree:
                    assert np.isclose(quad, exact, rtol=1e-13), (a, b)
                else:
                    assert not np.isclose(quad, exact, rtol=1e-6), (a, b)

    @pytest.mark.parametrize('quadrature', ['gauss', 'lobatto'])
    def test_no_spurious_zero_energy_modes(self, non_square_pixel_size, quadrature):
        """Element stiffness matrices of one Q9 element: only the exact null spaces.

        Laplace (9 x 9): rank 8 (constants). Plane elasticity (18 x 18): rank 15 (2 translations, 1 rotation).
        The Gauss-Lobatto rule integrates the stiffness inexactly but must not add zero-energy modes.
        """
        elem = Element.biquadratic_quad(pixel_size=non_square_pixel_size, quadrature=quadrature)
        B = np.asarray(elem.B_grad_at_pixel_dqnijk).reshape(2, 9, -1)        # [d, q, 16 stencil slots]
        nodes = np.where(np.abs(B).sum(axis=(0, 1)) > 0)[0]                  # the 9 real nodes
        assert len(nodes) == 9
        B = B[:, :, nodes]                                                   # [d, q, a]
        w = elem.quadrature_weights
        K_lap = np.einsum('q,dqa,dqb->ab', w, B, B)
        assert np.linalg.matrix_rank(K_lap, tol=1e-10 * np.abs(K_lap).max()) == 8
        # plane elasticity, unknowns (u_x, u_y) per node, strain (e_xx, e_yy, 2 e_xy)
        Bs = np.zeros((9, 3, 18))
        Bs[:, 0, 0::2] = B[0].T.T
        Bs[:, 1, 1::2] = B[1]
        Bs[:, 2, 0::2] = B[1]
        Bs[:, 2, 1::2] = B[0]
        lam, mu = 1.5, 1.0
        D = np.array([[lam + 2 * mu, lam, 0], [lam, lam + 2 * mu, 0], [0, 0, mu]])
        K_el = np.einsum('q,qia,ij,qjb->ab', w, Bs, D, Bs)
        assert np.linalg.matrix_rank(K_el, tol=1e-10 * np.abs(K_el).max()) == 15
