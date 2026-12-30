"""Added shell stretching helper derived from Chapter 9, Equation (9.2b).

This assignment implementation supplies the dependency used by shell_functions.
The edge energy is Es = 0.5 * ks * (length / refLen - 1)**2.
"""

import numpy as np


def gradEs_hessEs_Shell(x0, x1, refLen, ks):
    """Return the energy gradient (6,) and Hessian (6, 6) for one edge.

    Coordinates are ordered as [x0, y0, z0, x1, y1, z1]. The returned
    gradient has the positive energy-derivative sign.
    """
    node0 = np.asarray(x0, dtype=float)
    node1 = np.asarray(x1, dtype=float)
    edge = node1 - node0
    length = np.linalg.norm(edge)
    tangent = edge / length
    extension = length - refLen

    # I express the strain energy using its equivalent spring stiffness.
    spring_stiffness = ks / refLen**2
    edge_gradient = spring_stiffness * extension * tangent
    gradient = np.concatenate((-edge_gradient, edge_gradient))

    tangent_outer = np.outer(tangent, tangent)
    identity = np.eye(3)
    transverse_projection = identity - tangent_outer
    edge_hessian = spring_stiffness * (
        tangent_outer + extension / length * transverse_projection
    )
    hessian = np.block([
        [edge_hessian, -edge_hessian],
        [-edge_hessian, edge_hessian],
    ])

    return gradient, hessian
