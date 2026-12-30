"""
Discrete Elastic Rods (DER): a naturally curved rod, clamped at one end, deforming under gravity.

Copyright M. Khalid Jawed (khalidjm@seas.ucla.edu). License: CC BY-NC
You should use this code at your own risk.

Script version of modular_main_discrete_elastic_rods.py (originally a Colab notebook).
The helper functions are in der_functions.py (this folder); the gradients and Hessians
of the elastic energies are in Materials/appendix.

Adapted for Homework 3. Homework3.py calls solve_rod for each assignment case.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import LinAlgError, solve_banded

from der_functions import (
    computeTangent,
    assignOrthonormalAdaptedFrame,
    computeSpaceParallel,
    computeMaterialDirectors,
    getKappa,
    computeTimeParallel,
    getRefTwist,
    getFs,
    getFb,
    getFt,
)


RADIUS = 0.001  # Cross-sectional radius
DENSITY = 1000.0  # Density


@dataclass
class RodResult:
    """The initial state and the states at the requested output times."""

    times: np.ndarray
    q_history: np.ndarray
    integration_steps: int

    @property
    def final_q(self):
        return self.q_history[-1]

    @property
    def tip_z(self):
        return float(self.final_q[-1])

    @property
    def twist_angles(self):
        return self.final_q[3::4]

    @property
    def end_to_end_distance(self):
        first_node = self.final_q[:3]
        last_node = self.final_q[-3:]
        displacement = last_node - first_node
        distance = np.linalg.norm(displacement)
        return float(distance)


# ---------------------------------------------------------------------------
# Objective function: one implicit Euler step solved with Newton's method
# ---------------------------------------------------------------------------

def _banded_solve(J, f):
    # I store only the diagonals that can be nonzero. The forces link up to three nodes.
    matrix_size = len(f)
    width = min(10, matrix_size - 1)
    band = np.zeros((2 * width + 1, matrix_size))

    for offset in range(-width, width + 1):
        start = max(0, offset)
        stop = min(matrix_size, matrix_size + offset)
        band[width - offset, start:stop] = np.diag(J, k=offset)

    return solve_banded((width, width), band, f)


def objfun(
    qGuess, q0, u, a1, freeIndex, dt, tol, refTwist, massVector,
    EA, refLen, EI, GJ, voronoiRefLen, kappaBar, twistBar, Fg,
):
    q = qGuess
    # I copy the old reference twist so I can reuse it if the step fails.
    refTwist_iterate = refTwist.copy()

    for _ in range(100):
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            a1Iterate, a2Iterate = computeTimeParallel(a1, q0, q)
            tangent = computeTangent(q)
            refTwist_iterate = getRefTwist(a1Iterate, tangent, refTwist_iterate)
            theta = q[3::4]
            m1, m2 = computeMaterialDirectors(a1Iterate, a2Iterate, theta)

            Fb, Jb = getFb(q, m1, m2, kappaBar, EI, voronoiRefLen)
            Ft, Jt = getFt(q, refTwist_iterate, twistBar, GJ, voronoiRefLen)
            Fs, Js = getFs(q, EA, refLen)

            Forces = Fb + Ft + Fs + Fg
            JForces = Jb + Jt + Js

            trial_velocity = (q - q0) / dt
            velocity_change = trial_velocity - u
            inertia = (massVector / dt) * velocity_change
            f = inertia - Forces
            f_free = f[freeIndex]
            residual_magnitudes = np.abs(f_free)
            error = np.sum(residual_magnitudes)

        if not np.isfinite(error):
            raise FloatingPointError("The Newton residual became non-finite.")
        if error <= tol:
            return q, trial_velocity, a1Iterate, refTwist_iterate

        free_entries = np.ix_(freeIndex, freeIndex)
        J_free = -JForces[free_entries]
        diagonal_stride = len(freeIndex) + 1
        J_free.flat[::diagonal_stride] += massVector[freeIndex] / dt**2
        dq_free = _banded_solve(J_free, f_free)
        q[freeIndex] = q[freeIndex] - dq_free

    raise RuntimeError(f"Newton did not converge. Residual sum {error:.3e}.")


# ---------------------------------------------------------------------------
# Main DER
#
# Degrees of freedom and nodes: the rod is divided into nv nodes, i.e., ne = nv - 1
# edges, and the DOF vector has size ndof = 4*nv - 1:
# q = [x_1, y_1, z_1, theta^1, x_2, y_2, z_2, theta^2, ..., x_nv, y_nv, z_nv].
# ---------------------------------------------------------------------------

def solve_rod(
    n=52, length=0.2, young_modulus=10e6, gravity=9.81,
    natural_radius=0.0, dt=0.1, total_time=10.0,
    remove_natural_curvature=False,
):
    """Run the course DER simulator for one straight or curved rod case.

    The straight case interprets length as the free span past the clamp.
    The curved case interprets length as the arc length before discretization.
    All inputs use SI units.
    """
    if not isinstance(n, (int, np.integer)) or n < 3:
        raise ValueError("The rod needs an integer node count of at least three.")

    inputs = [length, young_modulus, gravity, natural_radius, dt, total_time]
    finite_inputs = np.isfinite(inputs)
    if not np.all(finite_inputs):
        raise ValueError("Rod and time parameters must be finite.")
    if min(length, young_modulus, dt) <= 0 or min(gravity, natural_radius, total_time) < 0:
        raise ValueError("Length, modulus, and dt must be positive. Other inputs must be nonnegative.")

    # Inputs
    nv = n
    ne = nv - 1  # number of edges
    ndof = 3 * nv + ne  # number of DOF = 4*nv - 1

    # Geometric parameters
    RodLength = length
    natR = natural_radius
    r0 = RADIUS

    # Matrix containing the nodes
    nodes = np.zeros((nv, 3))
    if natR == 0:
        # I start the free span at node 2. The first edge stays inside the clamp.
        dl = RodLength / (nv - 2)
        for c in range(nv):
            nodes[c, 0] = (c - 1) * dl
    else:
        dTheta = (RodLength / natR) * (1 / ne)
        for c in range(nv):
            nodes[c, 0] = natR * np.cos(c * dTheta)
            nodes[c, 1] = natR * np.sin(c * dTheta)
            nodes[c, 2] = 0

    # Elastic stiffness parameters
    # We will compute the elastic stiffness values (bending, twisting, and stretching), i.e., EI, GJ, and EA, based on the material properties and cross-sectional radius. We are assuming a rod with circular cross-section.

    # Material parameters
    Y = young_modulus  # Young's Modulus
    nu = 0.5  # Poisson's ratio
    G = Y / (2 * (1 + nu))  # Shear modulus

    # Stiffness variables
    EI = Y * np.pi * r0**4 / 4  # Bending stiffness
    GJ = G * np.pi * r0**4 / 2  # Shearing stiffness
    EA = Y * np.pi * r0**2  # Stretching stiffness

    # I use a tighter tolerance to resolve the small differences between meshes.
    tol = EI / RodLength**2 * 1e-5

    # Reference length (edge length)
    refLen = np.zeros(ne)
    for c in range(ne):  # loop over the edges
        dx = nodes[c+1, :] - nodes[c, :]
        refLen[c] = np.linalg.norm(dx)
    if np.min(refLen) <= 1e-12:
        raise ValueError("The starting geometry contains a collapsed edge.")

    # Mass
    rho = DENSITY
    length_for_mass = RodLength
    if natR == 0:
        # I include the fixed edge in the straight rod's mass.
        length_for_mass += dl

    totalM = np.pi * r0**2 * length_for_mass * rho
    dm = totalM / ne  # mass per edge
    massVector = np.zeros(ndof)
    for c in range(nv):  # Loop over nodes
        ind = [4*c, 4*c+1, 4*c+2]
        if c == 0:
            massVector[ind] = dm/2
        elif c == nv - 1:
            massVector[ind] = dm/2
        else:
            massVector[ind] = dm

    for c in range(ne):  # Loop over edges
        massVector[4*c+3] = 1/2 * dm * r0**2

    # External Force
    # Since this does not change with time, we define it here instead of within the time loop.

    # Gravity
    g = np.array([0, 0, -gravity])
    Fg = np.zeros(ndof)
    for c in range(nv):  # loop over the nodes
        ind = [4*c, 4*c+1, 4*c+2]
        Fg[ind] = massVector[ind] * g

    # Initial DOF vector
    q0 = np.zeros(ndof)
    for c in range(nv):
        ind = [4*c, 4*c+1, 4*c+2]
        q0[ind] = nodes[c, :]

    u = np.zeros_like(q0)  # Initialize velocity

    # Voronoi length (Length associated with each node)
    voronoiRefLen = np.zeros(nv)
    for c in range(nv):  # loop over the nodes
        if c == 0:
            voronoiRefLen[c] = 0.5 * refLen[c]
        elif c == nv - 1:
            voronoiRefLen[c] = 0.5 * refLen[c-1]
        else:
            voronoiRefLen[c] = 0.5 * (refLen[c-1] + refLen[c])

    # Reference frame (Space parallel transport at t=0)
    tangent = computeTangent(q0)
    a1_first, _ = assignOrthonormalAdaptedFrame(tangent[0, :])  # Arbitrary adapted frame on the first edge
    a1, a2 = computeSpaceParallel(a1_first, q0)

    # Material frame
    theta = q0[3::4]  # Extract theta
    m1, m2 = computeMaterialDirectors(a1, a2, theta)

    # Reference twist
    refTwist = np.zeros(nv)

    # Natural curvature
    kappaBar = getKappa(q0, m1, m2)
    if remove_natural_curvature:
        # For Q11 I keep the starting arc and set its natural curvature to zero.
        kappaBar = np.zeros_like(kappaBar)

    # Natural twist
    twistBar = np.zeros(nv)

    # Fixed and free DOFs
    fixedIndex = np.arange(0, 7)
    freeIndex = np.arange(fixedIndex.size, ndof)

    def advance(q, velocity, directors, reference_twist, interval, depth=0):
        try:
            initial_guess = q.copy()
            result = objfun(
                initial_guess, q, velocity, directors, freeIndex, interval, tol,
                reference_twist, massVector, EA, refLen, EI, GJ, voronoiRefLen,
                kappaBar, twistBar, Fg,
            )
        except (RuntimeError, LinAlgError, FloatingPointError, ValueError) as exc:
            if depth == 6:
                raise RuntimeError("Could not solve the implicit time interval.") from exc

            # If the step fails, I try two half steps and keep the same output time.
            half_interval = interval / 2
            next_depth = depth + 1
            middle = advance(q, velocity, directors, reference_twist, half_interval, next_depth)
            mid_q, mid_velocity, mid_directors, mid_twist, first_steps = middle

            end = advance(mid_q, mid_velocity, mid_directors, mid_twist, half_interval, next_depth)
            end_q, end_velocity, end_directors, end_twist, second_steps = end
            step_count = first_steps + second_steps
            return end_q, end_velocity, end_directors, end_twist, step_count

        return (*result, 1)

    # Time stepping loop
    Nsteps = 0
    if total_time:
        steps_needed = total_time / dt - 1e-12
        rounded_steps = np.ceil(steps_needed)
        Nsteps = int(rounded_steps)
        Nsteps = max(1, Nsteps)

    step_numbers = np.arange(Nsteps + 1, dtype=float)
    times = step_numbers * dt
    times[-1] = total_time
    q_history = np.empty((Nsteps + 1, ndof))
    q_history[0] = q0
    integration_steps = 0

    intervals = np.diff(times)
    for timeStep, interval in enumerate(intervals, start=1):
        try:
            q0, u, a1, refTwist, count = advance(q0, u, a1, refTwist, interval)
        except RuntimeError as exc:
            raise RuntimeError(f"Rod solve failed at t = {times[timeStep]:.6g} s.") from exc
        q_history[timeStep] = q0
        integration_steps += count

    return RodResult(times, q_history, integration_steps)
