"""Rotate a vector about an axis."""

import numpy as np


def rotateAxisAngle(vector, axis, angle):
    """Rotate vector about a unit axis through angle radians."""
    cosine = np.cos(angle)
    sine = np.sin(angle)
    cross_product = np.cross(axis, vector)
    axis_component = np.dot(axis, vector)

    vector_term = cosine * vector
    cross_term = sine * cross_product
    axis_term = (1.0 - cosine) * axis_component * axis
    return vector_term + cross_term + axis_term
