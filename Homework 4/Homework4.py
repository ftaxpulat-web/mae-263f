import numpy as np

from gradEb_hessEb_Shell import getTheta, gradEb_hessEb_Shell
from shell_functions import getEdgesAndHinges


def bending_energy(positions, natural_angle, bending_stiffness):
    angle = getTheta(positions)
    angle_change = angle - natural_angle
    energy = 0.5 * bending_stiffness * angle_change**2

    return energy


def main():
    print("Question 1:")

    # I split each square along its lower-left to upper-right diagonal.
    triangles = []

    for row in range(2):
        for column in range(2):
            bottom_left = 3 * row + column
            bottom_right = bottom_left + 1
            top_left = bottom_left + 3
            top_right = top_left + 1

            triangles.append([bottom_left, bottom_right, top_right])
            triangles.append([bottom_left, top_right, top_left])

    elements = np.array(triangles, dtype=int)
    edges, hinges = getEdgesAndHinges(elements)

    print(f"Number of triangles: {len(elements)}")
    print(f"Number of edges: {len(edges)}")
    print(f"Number of hinges: {len(hinges)}")
    print("Edges:")
    print(edges)
    print("Hinges [shared node 0, shared node 1, opposite node 2, opposite node 3]:")
    print(hinges)
    print()

    print("Question 2:")

    nodes = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.5, 1.0, 0.0],
        [0.5, -1.0, 1.0],
    ])

    positions = nodes.flatten()
    natural_angle = 0.0
    bending_stiffness = 1.0
    epsilon = 0.01

    initial_angle = getTheta(positions)
    angle_in_degrees = np.degrees(initial_angle)
    initial_energy = bending_energy(positions, natural_angle, bending_stiffness)

    print(f"Hinge angle: {initial_angle:.12f} rad")
    print(f"Hinge angle in degrees: {angle_in_degrees:.6f}")
    print(f"Bending energy: {initial_energy:.12f} J")
    print()

    changed_energies = np.zeros(12)

    # I start from the original hinge for every coordinate change.
    for coordinate in range(12):
        changed_positions = positions.copy()
        changed_positions[coordinate] += epsilon

        changed_energy = bending_energy(
            changed_positions, natural_angle, bending_stiffness
        )
        changed_energies[coordinate] = changed_energy

    coordinate_names = ["x", "y", "z"]

    for node in range(4):
        question = node + 3
        print(f"Question {question}:")

        for axis in range(3):
            coordinate = 3 * node + axis
            axis_name = coordinate_names[axis]
            original_value = positions[coordinate]
            changed_value = original_value + epsilon
            energy = changed_energies[coordinate]

            print(
                f"  {axis_name}: {original_value:.2f} to {changed_value:.2f} m"
                f" -> Eb = {energy:.12f} J"
            )

        print()

    print("Question 7:")
    print(f"Perturbation: {epsilon:.2f} m")

    # I keep full precision for the finite-difference calculation.
    energy_changes = changed_energies - initial_energy
    finite_difference_gradient = energy_changes / epsilon
    finite_difference_by_node = finite_difference_gradient.reshape(4, 3)

    for node in range(4):
        values = finite_difference_by_node[node]
        print(
            f"  x{node}: [{values[0]: .12f}, {values[1]: .12f},"
            f" {values[2]: .12f}] N"
        )

    print()
    print("Question 8:")

    energy_gradient, energy_hessian = gradEb_hessEb_Shell(
        positions, None, None, None, natural_angle, bending_stiffness
    )
    gradient_by_node = energy_gradient.reshape(4, 3)

    for node in range(4):
        values = gradient_by_node[node]
        print(
            f"  x{node}: [{values[0]: .12f}, {values[1]: .12f},"
            f" {values[2]: .12f}] N"
        )

    gradient_difference = finite_difference_gradient - energy_gradient
    absolute_differences = np.abs(gradient_difference)
    largest_difference = np.max(absolute_differences)

    print(f"Largest absolute difference: {largest_difference:.12f} N")
    print()


if __name__ == "__main__":
    main()
