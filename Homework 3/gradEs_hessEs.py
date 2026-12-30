"""Derivatives of the stretching energy of a single rod edge."""

import numpy as np


def gradEs_hessEs(node0, node1, rest_length, EA):
    """Return the gradient and Hessian of one edge's stretch energy."""
    edge = node1 - node0
    length = np.linalg.norm(edge)
    tangent = edge / length
    extension = length - rest_length
    stiffness = EA / rest_length

    edge_gradient = stiffness * extension * tangent
    gradient = np.concatenate((-edge_gradient, edge_gradient))

    # I include the change in the edge direction when differentiating the force.
    along_edge = np.outer(tangent, tangent)
    identity = np.eye(3)
    across_edge = identity - along_edge
    direction_change = (extension / length) * across_edge
    edge_hessian = stiffness * (along_edge + direction_change)

    hessian = np.empty((6, 6))
    hessian[:3, :3] = edge_hessian
    hessian[:3, 3:] = -edge_hessian
    hessian[3:, :3] = -edge_hessian
    hessian[3:, 3:] = edge_hessian

    return gradient, hessian
