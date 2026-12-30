"""Twist energy derivatives at the joint between two edges."""

import numpy as np


_IDENTITY = np.eye(3)
# This map converts changes in node positions into changes in the two edges.
_EDGE_MAP = np.array([[-1.0, 1.0, 0.0], [0.0, -1.0, 1.0]])
_EDGE_MAP = np.kron(_EDGE_MAP, _IDENTITY)
_POSITION_DOFS = np.array([0, 1, 2, 4, 5, 6, 8, 9, 10])
_POSITION_BLOCK = np.ix_(_POSITION_DOFS, _POSITION_DOFS)


def _cross_matrix(vector):
    x, y, z = vector
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def gradEt_hessEt_panetta(
    node0, node1, node2, theta_e, theta_f, refTwist, twistBar, voronoi_length, GJ
):
    """Use the current frames and DOF order [node0, theta_e, node1, theta_f, node2]."""
    incoming_edge = node1 - node0
    outgoing_edge = node2 - node1
    incoming_length = np.linalg.norm(incoming_edge)
    outgoing_length = np.linalg.norm(outgoing_edge)
    incoming_tangent = incoming_edge / incoming_length
    outgoing_tangent = outgoing_edge / outgoing_length

    tangent_dot = np.dot(incoming_tangent, outgoing_tangent)
    tangent_cross = np.cross(incoming_tangent, outgoing_tangent)
    denominator = 1.0 + tangent_dot
    curvature_binormal = 2.0 * tangent_cross / denominator

    twist_gradient = np.empty(11)
    twist_gradient[0:3] = -0.5 * curvature_binormal / incoming_length
    twist_gradient[8:11] = 0.5 * curvature_binormal / outgoing_length
    twist_gradient[4:7] = -twist_gradient[0:3] - twist_gradient[8:11]
    twist_gradient[3] = -1.0
    twist_gradient[7] = 1.0

    incoming_outer = np.outer(incoming_tangent, incoming_tangent)
    outgoing_outer = np.outer(outgoing_tangent, outgoing_tangent)
    incoming_tangent_change = (_IDENTITY - incoming_outer) / incoming_length
    outgoing_tangent_change = (_IDENTITY - outgoing_outer) / outgoing_length

    incoming_cross_matrix = _cross_matrix(incoming_tangent)
    outgoing_cross_matrix = _cross_matrix(outgoing_tangent)
    binormal_incoming_outer = np.outer(curvature_binormal, incoming_tangent)
    binormal_outgoing_outer = np.outer(curvature_binormal, outgoing_tangent)

    incoming_term = -2.0 * outgoing_cross_matrix - binormal_outgoing_outer
    outgoing_term = 2.0 * incoming_cross_matrix - binormal_incoming_outer
    incoming_binormal_change = (incoming_term @ incoming_tangent_change) / denominator
    outgoing_binormal_change = (outgoing_term @ outgoing_tangent_change) / denominator

    # I work with the two edges first, then convert back to node coordinates.
    incoming_length_term = binormal_incoming_outer / incoming_length
    outgoing_length_term = binormal_outgoing_outer / outgoing_length
    edge_hessian = np.empty((6, 6))
    edge_hessian[:3, :3] = 0.5 * (incoming_binormal_change - incoming_length_term) / incoming_length
    edge_hessian[:3, 3:] = 0.5 * outgoing_binormal_change / incoming_length
    edge_hessian[3:, :3] = 0.5 * incoming_binormal_change / outgoing_length
    edge_hessian[3:, 3:] = 0.5 * (outgoing_binormal_change - outgoing_length_term) / outgoing_length
    edge_hessian = (edge_hessian + edge_hessian.T) * 0.5

    twist_error = theta_f - theta_e + refTwist - twistBar
    stiffness = GJ / voronoi_length
    gradient = stiffness * twist_error * twist_gradient

    node_hessian = _EDGE_MAP.T @ edge_hessian @ _EDGE_MAP
    hessian = np.outer(twist_gradient, twist_gradient)
    hessian[_POSITION_BLOCK] += twist_error * node_hessian

    return gradient, stiffness * hessian
