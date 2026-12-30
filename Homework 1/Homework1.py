# Homework 1: modular mass-spring-damper simulator.

import numpy as np


def gradEs(xa, xb, k):
    # Return one spring's energy gradient with respect to (xa, xb).
    stretch = xb - xa
    # The two entries belong to endpoints A and B, in that order.
    # These are energy derivatives; their negatives are the spring forces.
    return k * stretch * np.array([-1.0, 1.0])


def hessEs(k):
    # Return one spring's energy Hessian with respect to (xa, xb).
    # Rows identify gradient entries; columns identify positions, both in (A, B) order.
    return k * np.array([[1.0, -1.0], [-1.0, 1.0]])


def dampingForce(xa_new, xb_new, xa_old, xb_old, b, dt):
    # Return one damper's residual contribution at endpoints (a, b).
    # Estimate each endpoint's new velocity from its change in position.
    ua_new = (xa_new - xa_old) / dt
    ub_new = (xb_new - xb_old) / dt
    # The damper responds to the difference between endpoint velocities.
    relative_velocity = ub_new - ua_new
    return b * relative_velocity * np.array([-1.0, 1.0])


def dampingJacobian(b, dt):
    # Return one damper's Jacobian with respect to (xa_new, xb_new).
    # Differentiating an estimated velocity with respect to position gives 1 / dt.
    return (b / dt) * np.array([[1.0, -1.0], [-1.0, 1.0]])


def getResidual(x_new, x_old, u_old, params):
    # Assemble the full residual, including the fixed wall's entry.
    # Read the parameters; N counts moving masses, excluding wall node 0.
    m = params["m"]
    k = params["k"]
    b = params["b"]
    g = params["g"]
    dt = params["dt"]
    N = len(x_new) - 1

    # Start with mass times estimated acceleration minus the gravity force.
    # The complete residual is zero when the moving-node equations are satisfied.
    u_new = (x_new - x_old) / dt
    f = (m / dt) * (u_new - u_old) - m * g

    # Visit each connection once, using the guessed new positions at both endpoints.
    # Spring i and damper i connect nodes i - 1 and i.
    for i in range(1, N + 1):
        spring_gradient = gradEs(x_new[i - 1], x_new[i], k[i])
        damper_contribution = dampingForce(
            x_new[i - 1], x_new[i],
            x_old[i - 1], x_old[i],
            b[i], dt
        )

        # First entry belongs to node i - 1; second entry belongs to node i.
        # Adds contributions from both connections at an interior mass.
        f[i - 1] += spring_gradient[0] + damper_contribution[0]
        f[i] += spring_gradient[1] + damper_contribution[1]

    return f


def getFJ(x_new, x_old, u_old, params):
    # Return the full residual and Jacobian, including the wall's entry.
    # Reuse the residual, then build the matrix describing how it changes with position.
    f = getResidual(x_new, x_old, u_old, params)
    m = params["m"]
    k = params["k"]
    b = params["b"]
    dt = params["dt"]
    N = len(x_new) - 1

    # Each mass's acceleration depends on its own position to give a diagonal term.
    J = np.diag(m / dt**2)
    for i in range(1, N + 1):
        # Keep the endpoints in the same order as the small spring and damper matrices.
        idx = [i - 1, i]
        element_block = hessEs(k[i]) + dampingJacobian(b[i], dt)
        # np.ix_ selects all four entries in rows and columns i - 1 and i.
        # Add the block so connections sharing a node contribute to the same entry.
        J[np.ix_(idx, idx)] += element_block

    return f, J


def implicitEulerStep(x_old, u_old, params):
    # Advance one time step while keeping node 0 fixed.
    # tol controls the allowed residual; max_iter limits corrections within this time step.
    dt = params["dt"]
    epsilon = params.get("tol", 1e-10)
    max_iter = params.get("max_iter", 100)

    # Copy the old positions to make the initial guess.
    x_new = np.array(x_old, dtype=float, copy=True)
    # Only nodes 1 through N can move; node 0 is the fixed wall.
    free = np.arange(1, len(x_new))

    for _ in range(max_iter):
        # The old state stays fixed throughout these Newton updates.
        f, J = getFJ(x_new, x_old, u_old, params)
        # Keep only the equations and position variables for moving nodes.
        J_free = J[np.ix_(free, free)]
        f_free = f[free]

        # Solve for the position correction, then subtract it from the current guess.
        delta_x_free = np.linalg.solve(J_free, f_free)
        x_new[free] -= delta_x_free

        # Measure the remaining equation mismatch after updating the position guess.
        f_updated = getResidual(x_new, x_old, u_old, params)
        error = np.linalg.norm(f_updated[free])
        if error < epsilon:
            # Once the positions are accepted, use them to calculate the new velocities.
            u_new = (x_new - x_old) / dt
            return x_new, u_new

    raise RuntimeError(f"Newton's method did not converge in {max_iter} iterations.")


def explicitEulerStep(x_old, u_old, params):
    # Advance one forward Euler step using only the old state.
    m = params["m"]
    k = params["k"]
    b = params["b"]
    g = params["g"]
    dt = params["dt"]
    N = len(x_old) - 1

    # Assemble all spring and damper terms using the old state.
    spring_damper_terms = np.zeros(N + 1)
    for i in range(1, N + 1):
        spring_gradient = gradEs(x_old[i - 1], x_old[i], k[i])
        # Forward Euler uses the known old velocities directly for damping.
        relative_velocity_old = u_old[i] - u_old[i - 1]
        damper_contribution = (
            b[i] * relative_velocity_old * np.array([-1.0, 1.0])
        )
        element_terms = spring_gradient + damper_contribution

        # Add each endpoint's contribution to that endpoint's equation.
        spring_damper_terms[i - 1] += element_terms[0]
        spring_damper_terms[i] += element_terms[1]

    # Exclude the wall before dividing by mass, since its mass entry is zero.
    free = np.arange(1, N + 1)
    a_free = g - spring_damper_terms[free] / m[free]

    # Both updates use old values.
    x_new = np.array(x_old, dtype=float, copy=True)
    u_new = np.array(u_old, dtype=float, copy=True)
    x_new[free] = x_old[free] + dt * u_old[free]
    u_new[free] = u_old[free] + dt * a_free
    # Enforce the fixed-wall position and velocity.
    x_new[0] = 0.0
    u_new[0] = 0.0

    return x_new, u_new


def runQuestion1():
    # Run Question 1: one mass in free fall for one second.
    # A zero stiffness and damping coefficient leave only gravity acting on the mass.
    N = 1
    params = {
        "m": np.array([0.0, 1.0]),
        "k": np.zeros(N + 1),
        "b": np.zeros(N + 1),
        "g": 9.8,
        "dt": 0.001,
        "tol": 1e-6,
    }
    # Start from rest; the arrays include the wall and the one moving mass.
    x = np.zeros(N + 1)
    u = np.zeros(N + 1)
    # T / dt determines how many Euler time steps are needed.
    T = 1.0
    num_steps = int(round(T / params["dt"]))

    for _ in range(num_steps):
        # The returned state becomes the old state for the next call.
        x, u = implicitEulerStep(x, u, params)

    print(f"Question 1: {num_steps} implicit Euler time steps.")
    print(f"x1 at t = {T:g} s: {x[1]:.10f} m")
    print(f"u1 at t = {T:g} s: {u[1]:.10f} m/s")
    return x, u


def simulateImplicit(params, T):
    # Run implicit Euler from rest and store every position and velocity.
    dt = params["dt"]
    N = len(params["m"]) - 1
    num_steps = int(round(T / dt))
    # Histories have one row per time and one column per node.
    # Row 0 stores the initial state: zero positions and velocities.
    times = np.arange(num_steps + 1) * dt
    positions = np.zeros((num_steps + 1, N + 1))
    velocities = np.zeros_like(positions)

    # Advance from each stored state and save the returned state in the next row.
    for step in range(num_steps):
        positions[step + 1], velocities[step + 1] = implicitEulerStep(
            positions[step], velocities[step], params
        )

    return times, positions, velocities


def runQuestions2Through9():
    # Run Questions 2-9 and select answers from the simulation results.
    # These lists contain the moving nodes only; a wall entry is added below.
    cases = {
        # Questions 2-4: free fall and damping, with no spring stiffness.
        2: {
            "m": [1, 2, 3], "k": [0, 0, 0], "b": [0, 0, 0],
            "dt": 0.001, "T": 2.0, "quantity": "x", "node": 3,
            "options": [9.8, 19.6, 39.2, 58.8],
        },
        3: {
            "m": [1], "k": [0], "b": [2],
            "dt": 0.01, "T": 20.0, "quantity": "u", "node": 1,
            "options": [2.45, 4.9, 9.8, 19.6],
        },
        4: {
            "m": [1, 1], "k": [0, 0], "b": [2, 2],
            "dt": 0.01, "T": 20.0, "quantity": "u", "node": 2,
            "options": [2.45, 4.9, 9.8, 14.7],
        },
        # Questions 5-7: damped spring systems approaching their equilibrium positions.
        5: {
            "m": [1], "k": [10], "b": [1],
            "dt": 0.01, "T": 50.0, "quantity": "x", "node": 1,
            "options": [0.98, 1.96, 4.9, 9.8],
        },
        6: {
            "m": [1, 1, 1, 1, 1],
            "k": [10, 10, 10, 10, 10], "b": [5, 5, 5, 5, 5],
            "dt": 0.01, "T": 100.0, "quantity": "x", "node": 5,
            "options": [2.94, 4.9, 14.7, 29.4],
        },
        7: {
            "m": [1, 2, 3], "k": [10, 20, 30], "b": [5, 10, 15],
            "dt": 0.01, "T": 100.0, "quantity": "x", "node": 3,
            "options": [5.88, 9.31, 11.76, 17.64],
        },
        # Questions 8-9: the same undamped oscillator with two different time intervals.
        8: {
            "m": [1], "k": [1], "b": [0],
            "dt": 0.1, "T": 100.0, "quantity": "x", "node": 1,
            # Option (d) describes divergence rather than a numeric value.
            "options": [0.0, 9.8, 19.6],
        },
        9: {
            "m": [1], "k": [1], "b": [0],
            "dt": 0.01, "T": 100.0, "quantity": "amplitude", "node": 1,
        },
    }
    results = {}

    for question, case in cases.items():
        # Prepend the wall entry so array indices match the node and element numbers.
        params = {
            "m": np.array([0.0] + case["m"], dtype=float),
            "k": np.array([0.0] + case["k"], dtype=float),
            "b": np.array([0.0] + case["b"], dtype=float),
            "g": 9.8, "dt": case["dt"], "tol": 1e-6,
        }
        # Run this case and retain its histories for inspecting the selected mass.
        times, positions, velocities = simulateImplicit(params, case["T"])
        node = case["node"]
        result = {
            "params": params, "times": times,
            "positions": positions, "velocities": velocities,
            "quantity": case["quantity"], "node": node,
        }

        if question in (8, 9):
            # omega is the natural frequency; equilibrium is where the spring balances gravity.
            omega = np.sqrt(params["k"][1] / params["m"][1])
            equilibrium = params["m"][1] * params["g"] / params["k"][1]
            # Combine displacement from equilibrium and scaled velocity to measure amplitude.
            result["amplitude"] = float(np.hypot(
                positions[-1, 1] - equilibrium, velocities[-1, 1] / omega
            ))

        # Read the final position, velocity, or amplitude requested by this question.
        if case["quantity"] == "x":
            value = float(positions[-1, node])
            unit = "m"
        elif case["quantity"] == "u":
            value = float(velocities[-1, node])
            unit = "m/s"
        else:
            value = result["amplitude"]
            unit = "m"
        result["value"] = value

        if question != 9:
            # Choose the handout's numeric answer closest to the simulated value.
            options = np.array(case["options"])
            option_index = int(np.argmin(np.abs(options - value)))
            result["answer"] = "abcd"[option_index]
            result["option_value"] = float(options[option_index])
            print(
                f"Question {question}: {case['quantity']}{node} at "
                f"t = {case['T']:g} s is {value:.10f} {unit}; "
                f"answer ({result['answer']}) {result['option_value']:g} {unit}."
            )
        else:
            # Compare with Question 8, which uses a larger dt.
            larger_step_amplitude = results[8]["amplitude"]
            if np.isclose(value, larger_step_amplitude):
                result["answer"] = "c"
            elif value > larger_step_amplitude:
                result["answer"] = "a"
            else:
                result["answer"] = "b"
            result["comparison_amplitude"] = larger_step_amplitude
            print(
                f"Question 9: amplitude at t = 100 s is {value:.10f} m "
                f"with dt = 0.01, versus {larger_step_amplitude:.10f} m "
                f"with dt = 0.1; answer ({result['answer']})."
            )

        results[question] = result

    return results


def simulateExplicit(params, T):
    # Run forward Euler from rest and store every position and velocity.
    dt = params["dt"]
    N = len(params["m"]) - 1
    num_steps = int(round(T / dt))
    # Rows record times and columns record nodes; row 0 starts the system from rest.
    times = np.arange(num_steps + 1) * dt
    positions = np.zeros((num_steps + 1, N + 1))
    velocities = np.zeros_like(positions)

    # Store each new state so it becomes the old state for the next forward Euler step.
    for step in range(num_steps):
        positions[step + 1], velocities[step + 1] = explicitEulerStep(
            positions[step], velocities[step], params
        )

    return times, positions, velocities


def plotQuestion10(times, positions, params, output_path=None):
    # Save the Question 10 plot with a first-ten-seconds view for Question 11.
    from pathlib import Path
    import matplotlib.pyplot as plt

    # Save beside this script by default, or use the caller's chosen output path.
    if output_path is None:
        output_path = Path(__file__).resolve().parent / "question10_explicit_euler.png"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Extract mass 1's simulated positions and calculate its exact undamped motion from rest.
    x = positions[:, 1]
    omega = np.sqrt(params["k"][1] / params["m"][1])
    equilibrium = params["m"][1] * params["g"] / params["k"][1]
    exact_x = equilibrium * (1.0 - np.cos(omega * times))
    # Select the first 10 seconds and find their largest sampled position for Question 11.
    early = times <= 10.0
    early_times, early_x = times[early], x[early]
    peak_index = int(np.argmax(early_x))
    peak_time, peak_x = early_times[peak_index], early_x[peak_index]

    # Build two views: the full 100-second run and a closer view of the first 10 seconds.
    with plt.rc_context({
        "font.size": 11, "axes.spines.top": False,
        "axes.spines.right": False, "axes.labelcolor": "#263238",
        "xtick.color": "#455A64", "ytick.color": "#455A64",
    }):
        fig, axes = plt.subplots(
            2, 1, figsize=(11, 8), layout="constrained",
            gridspec_kw={"height_ratios": [1.25, 1.0]},
        )
        fig.suptitle(
            "Forward Euler: undamped mass-spring system\n"
            "m = 1 kg, k = 1 N/m, b = 0, g = 9.8 m/s^2, dt = 0.1 s",
            fontsize=14,
        )

        # slice(None) uses every time sample; early selects only the first 10 seconds.
        for ax, mask in ((axes[0], slice(None)), (axes[1], early)):
            ax.plot(times[mask], x[mask], color="#2452A3", linewidth=1.8,
                    label="Forward Euler simulation")
            ax.plot(times[mask], exact_x[mask], color="#2A9D8F", linewidth=1.3,
                    linestyle="--", label="Exact physical solution")
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Position x1 (m)")
            ax.grid(True, color="#E5E7EB", linewidth=0.8)
            ax.legend(loc="upper left", frameon=False, fontsize=10)

        # Set each panel's range and mark the maximum in the first-10-seconds view.
        axes[0].set_title("Question 10: oscillations grow over 0-100 seconds", loc="left")
        axes[0].set_xlim(0, 100)
        axes[1].set_title("Question 11: first 10 seconds", loc="left")
        axes[1].set_xlim(0, 10)
        axes[1].set_ylim(float(early_x.min()) - 2, float(early_x.max()) + 7)
        axes[1].scatter([peak_time], [peak_x], color="#D97706", s=36, zorder=5)
        axes[1].annotate(
            f"Maximum: {peak_x:.3f} m\nat {peak_time:.1f} s",
            xy=(peak_time, peak_x), xytext=(peak_time - 3.2, peak_x + 3.5),
            fontsize=10, color="#92400E",
            arrowprops={"arrowstyle": "->", "color": "#D97706"},
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9},
        )
        # Write the finished image and release the figure after saving.
        fig.savefig(output_path, dpi=180, facecolor="white")
        plt.close(fig)

    return str(output_path.resolve())


def runQuestions10And11(output_path=None):
    # Solve Questions 10 and 11 using forward Euler with dt = 0.1 s.
    # Both questions use this undamped single-mass system and share one 100-second run.
    params = {
        "m": np.array([0.0, 1.0]), "k": np.array([0.0, 1.0]),
        "b": np.array([0.0, 0.0]), "g": 9.8, "dt": 0.1,
    }
    times, positions, velocities = simulateExplicit(params, 100.0)
    # Track oscillation size using position relative to equilibrium and scaled velocity.
    omega = np.sqrt(params["k"][1] / params["m"][1])
    equilibrium = params["m"][1] * params["g"] / params["k"][1]
    amplitude = np.hypot(positions[:, 1] - equilibrium, velocities[:, 1] / omega)

    # Classify the motion: no movement, steady oscillations, growth, or shrinkage.
    if np.allclose(positions[:, 1], 0.0):
        answer10 = "d"
    elif np.isclose(amplitude[-1], amplitude[0]):
        answer10 = "c"
    elif amplitude[-1] > amplitude[0]:
        answer10 = "a"
    else:
        answer10 = "b"

    # Question 11 uses only samples from 0 through 10 seconds, including both endpoints.
    first_ten_steps = int(round(10.0 / params["dt"]))
    peak_index = int(np.argmax(positions[:first_ten_steps + 1, 1]))
    max_position = float(positions[peak_index, 1])
    max_time = float(times[peak_index])
    # Match the sampled maximum to the nearest answer and generate the shared plot.
    options11 = np.array([9.8, 18.2, 19.6, 25.5])
    answer11 = "abcd"[int(np.argmin(np.abs(options11 - max_position)))]
    plot_path = plotQuestion10(times, positions, params, output_path)

    print(
        f"Question 10: amplitude grows from {amplitude[0]:.6f} m to "
        f"{amplitude[-1]:.6f} m over 100 s; answer ({answer10})."
    )
    print(
        f"Question 11: maximum x1 over 0-10 s is {max_position:.10f} m "
        f"at t = {max_time:g} s; answer ({answer11}) 25.5 m."
    )
    print(f"Question 10 plot: {plot_path}")
    return {
        "params": params, "times": times, "positions": positions,
        "velocities": velocities, "amplitude": amplitude,
        "question10_answer": answer10, "question11_answer": answer11,
        "max_position_first10": max_position, "time_max_first10": max_time,
        "plot_path": plot_path,
    }


# Execute all question runners only when this file is run directly.
if __name__ == "__main__":
    final_x, final_u = runQuestion1()
    question_results = runQuestions2Through9()
    explicit_results = runQuestions10And11()
