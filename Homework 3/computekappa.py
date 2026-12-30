"""Material curvature of the joint between two DER edges."""

import numpy as np


def computekappa(node0, node1, node2, m1e, m2e, m1f, m2f):
    """Return the two discrete curvature components at node1."""
    incoming_edge = node1 - node0
    outgoing_edge = node2 - node1
    incoming_length = np.linalg.norm(incoming_edge)
    outgoing_length = np.linalg.norm(outgoing_edge)
    incoming_tangent = incoming_edge / incoming_length
    outgoing_tangent = outgoing_edge / outgoing_length

    tangent_cross = np.cross(incoming_tangent, outgoing_tangent)
    tangent_dot = np.dot(incoming_tangent, outgoing_tangent)
    curvature_binormal = 2.0 * tangent_cross / (1.0 + tangent_dot)

    first_director_sum = m1e + m1f
    second_director_sum = m2e + m2f
    first_component = 0.5 * np.dot(curvature_binormal, second_director_sum)
    second_component = -0.5 * np.dot(curvature_binormal, first_director_sum)
    return np.array([first_component, second_component])
