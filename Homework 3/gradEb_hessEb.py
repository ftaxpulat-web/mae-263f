"""Bending energy gradient and Hessian for the DER solver.

The solver stores each joint as [node0, theta_e, node1, theta_f, node2].
As an edge moves, its material directors follow by parallel transport.
"""

import numpy as np


# I work with edge vectors first, then use this map to get node derivatives.
_EDGE_MAP = np.zeros((8, 11))
_EDGE_MAP[:3, :3] = -np.eye(3)
_EDGE_MAP[:3, 4:7] = np.eye(3)
_EDGE_MAP[3, 3] = 1
_EDGE_MAP[4:7, 4:7] = -np.eye(3)
_EDGE_MAP[4:7, 8:11] = np.eye(3)
_EDGE_MAP[7, 7] = 1


def _tangent_derivatives(edge, start):
    length = np.linalg.norm(edge, axis=-1)
    if np.any(length < 1e-12):
        raise ValueError("Bending derivatives require nonzero edge lengths.")

    tangent = edge / length[:, None]
    identity = np.eye(3)
    tangent_product = tangent[:, :, None] * tangent[:, None, :]
    projection = identity - tangent_product

    # j and k index the derivatives. i indexes the tangent component.
    t_j = tangent[:, :, None, None]
    t_k = tangent[:, None, :, None]
    t_i = tangent[:, None, None, :]
    length_squared = length[:, None, None, None] ** 2
    second = (
        3 * t_j * t_k * t_i
        - identity[None, :, None, :] * t_k
        - identity[None, None, :, :] * t_j
        - identity[None, :, :, None] * t_i
    ) / length_squared

    edge_slice = slice(start, start + 3)
    joint_count = len(edge)
    first_full = np.zeros((joint_count, 8, 3))
    second_full = np.zeros((joint_count, 8, 8, 3))
    first_full[:, edge_slice] = projection / length[:, None, None]
    second_full[:, edge_slice, edge_slice] = second
    return tangent, length, projection, first_full, second_full


def _director_derivatives(director, spin_derivative, tangent, length, projection, start):
    # I include changes from both edge motion and rotation about the edge.
    m_j = director[:, :, None, None]
    m_k = director[:, None, :, None]
    t_j = tangent[:, :, None, None]
    t_k = tangent[:, None, :, None]
    t_i = tangent[:, None, None, :]

    edge_slice = slice(start, start + 3)
    angle_index = start + 3
    joint_count = len(tangent)
    first = np.zeros((joint_count, 8, 3))
    second = np.zeros((joint_count, 8, 8, 3))

    edge_change = -director[:, :, None] * tangent[:, None, :]
    first[:, edge_slice] = edge_change / length[:, None, None]
    first[:, angle_index] = spin_derivative

    length_squared = length[:, None, None, None] ** 2
    second[:, edge_slice, edge_slice] = (
        (m_j * t_k + m_k * t_j) * t_i
        - 0.5 * (m_j * projection[:, None, :, :] + m_k * projection[:, :, None, :])
    ) / length_squared

    spin_change = -spin_derivative[:, :, None] * tangent[:, None, :]
    mixed = spin_change / length[:, None, None]
    second[:, edge_slice, angle_index] = mixed
    second[:, angle_index, edge_slice] = mixed
    second[:, angle_index, angle_index] = -director
    return first, second


def _dot_derivatives(u, first_u, second_u, v, first_v, second_v):
    value = np.einsum("ni,ni->n", u, v)
    gradient_from_u = np.einsum("nji,ni->nj", first_u, v)
    gradient_from_v = np.einsum("ni,nji->nj", u, first_v)
    gradient = gradient_from_u + gradient_from_v

    first_v_transposed = first_v.swapaxes(1, 2)
    mixed = first_u @ first_v_transposed
    mixed_transposed = mixed.swapaxes(1, 2)
    hessian_from_u = np.einsum("njki,ni->njk", second_u, v)
    hessian_from_v = np.einsum("ni,njki->njk", u, second_v)
    hessian = hessian_from_u + hessian_from_v + mixed + mixed_transposed
    return value, gradient, hessian


def _curvature_derivatives(
    cross, cross_gradient, cross_hessian, director_sum, director_gradient, director_hessian,
    denominator, denominator_gradient, denominator_hessian,
):
    numerator, numerator_gradient, numerator_hessian = _dot_derivatives(
        cross, cross_gradient, cross_hessian,
        director_sum, director_gradient, director_hessian,
    )
    curvature = numerator / denominator
    gradient = (
        numerator_gradient - curvature[:, None] * denominator_gradient
    ) / denominator[:, None]

    mixed = gradient[:, :, None] * denominator_gradient[:, None, :]
    mixed_transposed = mixed.swapaxes(1, 2)
    hessian = (
        numerator_hessian
        - curvature[:, None, None] * denominator_hessian
        - mixed
        - mixed_transposed
    ) / denominator[:, None, None]
    return curvature, gradient, hessian


def gradEb_hessEb_batch(node0, node1, node2, m1e, m2e, m1f, m2f, kappaBar, l_k, EI):
    """Return the bending gradient and Hessian for each interior node.

    The node and director arrays have shape (n, 3). kappaBar has the two
    rest curvature components at each joint. l_k has the average of the
    neighboring rest lengths. EI can be one stiffness or an array of n
    stiffnesses. The outputs have shape (n, 11) and (n, 11, 11).
    """
    edge_e = node1 - node0
    edge_f = node2 - node1
    tangent_e, length_e, projection_e, first_e, second_e = _tangent_derivatives(edge_e, 0)
    tangent_f, length_f, projection_f, first_f, second_f = _tangent_derivatives(edge_f, 4)

    denominator, denominator_gradient, denominator_hessian = _dot_derivatives(
        tangent_e, first_e, second_e, tangent_f, first_f, second_f,
    )
    denominator += 1
    if np.any(denominator < 1e-10):
        raise ValueError("Bending curvature is singular for opposite adjacent tangents.")

    cross = np.cross(tangent_e, tangent_f)
    cross_first_e = np.cross(first_e, tangent_f[:, None, :])
    cross_first_f = np.cross(tangent_e[:, None, :], first_f)
    cross_gradient = cross_first_e + cross_first_f

    cross_second_e = np.cross(second_e, tangent_f[:, None, None, :])
    cross_second_f = np.cross(tangent_e[:, None, None, :], second_f)
    cross_mixed = np.cross(first_e[:, :, None, :], first_f[:, None, :, :])
    cross_mixed_transposed = cross_mixed.swapaxes(1, 2)
    cross_hessian = cross_second_e + cross_second_f + cross_mixed + cross_mixed_transposed

    # The first curvature component uses the second material directors.
    dm2e, ddm2e = _director_derivatives(m2e, -m1e, tangent_e, length_e, projection_e, 0)
    dm2f, ddm2f = _director_derivatives(m2f, -m1f, tangent_f, length_f, projection_f, 4)
    director_sum = m2e + m2f
    director_gradient = dm2e + dm2f
    director_hessian = ddm2e + ddm2f
    kappa1, dkappa1, ddkappa1 = _curvature_derivatives(
        cross, cross_gradient, cross_hessian,
        director_sum, director_gradient, director_hessian,
        denominator, denominator_gradient, denominator_hessian,
    )

    # The second component uses the first material directors with a minus sign.
    dm1e, ddm1e = _director_derivatives(m1e, m2e, tangent_e, length_e, projection_e, 0)
    dm1f, ddm1f = _director_derivatives(m1f, m2f, tangent_f, length_f, projection_f, 4)
    director_sum = -m1e - m1f
    director_gradient = -dm1e - dm1f
    director_hessian = -ddm1e - ddm1f
    kappa2, dkappa2, ddkappa2 = _curvature_derivatives(
        cross, cross_gradient, cross_hessian,
        director_sum, director_gradient, director_hessian,
        denominator, denominator_gradient, denominator_hessian,
    )

    difference1 = kappa1 - kappaBar[:, 0]
    difference2 = kappa2 - kappaBar[:, 1]
    rest_length = np.asarray(l_k)
    stiffness = EI / rest_length
    gradient = stiffness[:, None] * (
        difference1[:, None] * dkappa1 + difference2[:, None] * dkappa2
    )

    hessian = stiffness[:, None, None] * (
        dkappa1[:, :, None] * dkappa1[:, None, :]
        + dkappa2[:, :, None] * dkappa2[:, None, :]
        + difference1[:, None, None] * ddkappa1
        + difference2[:, None, None] * ddkappa2
    )

    node_gradient = gradient @ _EDGE_MAP
    mapped_hessian = _EDGE_MAP.T @ hessian
    node_hessian = mapped_hessian @ _EDGE_MAP
    return node_gradient, node_hessian


def gradEb_hessEb(node0, node1, node2, m1e, m2e, m1f, m2f, kappaBar, l_k, EI):
    """Single-joint interface used by the course's getFb function."""
    rows = (node0, node1, node2, m1e, m2e, m1f, m2f, kappaBar)
    arrays = [np.asarray(row) for row in rows]
    batch = [array[None, :] for array in arrays]
    rest_lengths = np.array([l_k])
    gradient, hessian = gradEb_hessEb_batch(*batch, rest_lengths, EI)
    return gradient[0], hessian[0]
