"""Run the beam-theory calculations and DER cases for MAE 263F Homework 3."""

import numpy as np

from main_discrete_elastic_rods import DENSITY, RADIUS, solve_rod


LENGTH = 0.2  # Free length in Part 1 and initial arc length in Part 2, in m
YOUNG_MODULUS = 10.0e6  # Pa
GRAVITY = 9.81  # m/s^2
SMALL_GRAVITY = 0.05  # m/s^2


def beam_deflection(young_modulus, gravity):
    """Downward tip deflection of a uniformly loaded cantilever, in m."""
    area = np.pi * RADIUS**2
    second_moment = np.pi * RADIUS**4 / 4.0
    load_per_length = DENSITY * area * gravity

    numerator = load_per_length * LENGTH**4
    denominator = 8.0 * young_modulus * second_moment
    return numerator / denominator


def relative_difference(der_deflection, eb_deflection):
    difference = der_deflection - eb_deflection
    return abs(difference) / eb_deflection


def last_second(result):
    cutoff = result.times[-1] - 1.0
    samples = result.times >= cutoff - 1.0e-12
    return result.q_history[samples]


def settlement_change(result, quantity):
    """Measure how much a value changed over the last second, as a percentage."""
    final_second = last_second(result)
    measurements = quantity(final_second)
    change = np.ptp(measurements)
    final_magnitude = abs(measurements[-1])

    if final_magnitude == 0.0:
        return 0.0 if change == 0.0 else np.inf

    return 100.0 * change / final_magnitude


def tip_z(history):
    return history[:, -1]


def end_to_end(history):
    first_nodes = history[:, :3]
    last_nodes = history[:, -3:]
    end_to_end_vectors = last_nodes - first_nodes
    return np.linalg.norm(end_to_end_vectors, axis=1)


def print_comparison(label, result, young_modulus, gravity):
    der_deflection = -result.tip_z
    eb_deflection = beam_deflection(young_modulus, gravity)
    error = relative_difference(der_deflection, eb_deflection)
    error_percent = 100.0 * error
    movement = settlement_change(result, tip_z)

    print(
        f"  {label:<15} DER {der_deflection:.8f} m  EB {eb_deflection:.8f} m  "
        f"difference {error_percent:6.2f}%  final-second range {movement:.3g}%",
        flush=True,
    )
    return error


def main():
    print("Part 1  Straight clamped cantilever", flush=True)
    small_beam_deflection = beam_deflection(YOUNG_MODULUS, SMALL_GRAVITY)
    small_beam_deflection_mm = 1e3 * small_beam_deflection
    print(f"Q1  Small-gravity beam prediction = {small_beam_deflection_mm:.6f} mm", flush=True)

    small_load = solve_rod(gravity=SMALL_GRAVITY)
    print("Q2  Small-gravity DER simulation", flush=True)
    print_comparison("N = 52", small_load, YOUNG_MODULUS, SMALL_GRAVITY)
    print("Q3  The first edge lies inside the clamp. The free span begins at node 2.", flush=True)

    print("Q4  Mesh refinement at fixed free length and small gravity", flush=True)
    for n in (22, 42, 82):
        result = solve_rod(n=n, gravity=SMALL_GRAVITY)
        print_comparison(f"N = {n}", result, YOUNG_MODULUS, SMALL_GRAVITY)

    print("Q5  Young's modulus sweep at full gravity", flush=True)
    full_gravity = solve_rod()
    stiff_enough = []
    for modulus_mpa in (10, 30, 100, 300, 1000):
        modulus = 1.0e6 * modulus_mpa
        # I reuse the default full-gravity result in both sweeps and Q7.
        if modulus == YOUNG_MODULUS:
            result = full_gravity
        else:
            result = solve_rod(young_modulus=modulus)

        error = print_comparison(f"E = {modulus_mpa} MPa", result, modulus, GRAVITY)
        if error < 0.20:
            stiff_enough.append(modulus_mpa)

    smallest_modulus = min(stiff_enough)
    print(f"  Smallest tested modulus below 20% = {smallest_modulus} MPa", flush=True)

    print("Q6  Gravity sweep at E = 10 MPa", flush=True)
    heavy_enough = []
    for gravity in (0.1, 0.3, 1.0, 3.0, GRAVITY):
        if gravity == GRAVITY:
            result = full_gravity
        else:
            result = solve_rod(gravity=gravity)

        error = print_comparison(f"g = {gravity:g} m/s^2", result, YOUNG_MODULUS, gravity)
        if error > 0.20:
            heavy_enough.append(gravity)

    smallest_gravity = min(heavy_enough)
    print(f"  Smallest tested gravity above 20% = {smallest_gravity:g} m/s^2", flush=True)

    print("Q7  Default full-gravity simulation", flush=True)
    print_comparison("N = 52", full_gravity, YOUNG_MODULUS, GRAVITY)
    print("Q8  The beam formula assumes small slopes. The DER model updates the "
          "rod geometry as the cantilever bends.", flush=True)

    print("\nPart 2  Naturally curved rod", flush=True)
    curved = solve_rod(n=50, natural_radius=0.02)
    curved_tip_movement = settlement_change(curved, tip_z)
    print(
        f"Q9  Final tip z = {curved.tip_z:.8f} m  "
        f"final-second range {curved_tip_movement:.3g}%",
        flush=True,
    )

    print("Q10  Largest absolute edge twist angle and its final-second variation", flush=True)
    for name, result in (("Straight", full_gravity), ("Curved", curved)):
        twist_magnitudes = np.abs(result.twist_angles)
        maximum_twist = np.max(twist_magnitudes)

        final_second = last_second(result)
        recent_twist_angles = final_second[:, 3::4]
        range_by_edge = np.ptp(recent_twist_angles, axis=0)
        maximum_twist_range = np.max(range_by_edge)

        print(
            f"  {name:<8} max |theta| {maximum_twist:.8e} rad  "
            f"max final-second range {maximum_twist_range:.3e} rad",
            flush=True,
        )

    straightening = solve_rod(
        n=50,
        natural_radius=0.02,
        gravity=0.0,
        remove_natural_curvature=True,
    )
    initial_state = straightening.q_history[:1]
    initial_distances = end_to_end(initial_state)
    start_distance = initial_distances[0]
    end_distance = straightening.end_to_end_distance
    movement = settlement_change(straightening, end_to_end)
    print(
        f"Q11  End-to-end distance {start_distance:.8f} m to {end_distance:.8f} m  "
        f"final-second range {movement:.3g}%",
        flush=True,
    )

    output_intervals = len(straightening.times) - 1
    if straightening.integration_steps > output_intervals:
        print(
            f"  {straightening.integration_steps} internal steps for "
            f"{output_intervals} output intervals",
            flush=True,
        )


if __name__ == "__main__":
    main()
