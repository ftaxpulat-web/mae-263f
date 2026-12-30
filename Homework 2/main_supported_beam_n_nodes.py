import os
import sys
from pathlib import Path

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'appendix'))

import numpy as np
import matplotlib.pyplot as plt

from gradEb import gradEb
from hessEb import hessEb
from gradEs import gradEs
from hessEs import hessEs


def getFb(q, EI, deltaL):
    """I add the bending contributions from the interior nodes."""
    ndof = q.size
    nv = ndof // 2
    Fb = np.zeros(ndof)
    Jb = np.zeros((ndof, ndof))

    for k in range(1, nv - 1):
        idx = np.arange(2*k - 2, 2*k + 4)
        Fb[idx] -= gradEb(*q[idx], 0, deltaL, EI)
        Jb[np.ix_(idx, idx)] -= hessEb(*q[idx], 0, deltaL, EI)

    return Fb, Jb


def getFs(q, EA, deltaL):
    """I add the stretching contributions from each segment."""
    ndof = q.size
    nv = ndof // 2
    Fs = np.zeros(ndof)
    Js = np.zeros((ndof, ndof))

    for k in range(nv - 1):
        idx = np.arange(2*k, 2*k + 4)
        Fs[idx] -= gradEs(*q[idx], deltaL, EA)
        Js[np.ix_(idx, idx)] -= hessEs(*q[idx], deltaL, EA)

    return Fs, Js


def build_model(nv=50, P=2000.0):
    """I collect the beam parameters, point load, and support indices here."""
    if nv < 3 or int(nv) != nv:
        raise ValueError('nv must be an integer of at least 3.')
    if not np.isfinite(P) or P < 0:
        raise ValueError('P must be a finite, nonnegative downward load.')
    nv = int(nv)
    ndof = 2 * nv

    RodLength = 1.0
    R = 0.013
    r = 0.011
    Y = 70e9
    rho = 2700.0
    d = 0.75

    deltaL = RodLength / (nv - 1)
    area = np.pi * (R**2 - r**2)
    EI = Y * np.pi * (R**4 - r**4) / 4
    EA = Y * area
    m = area * RodLength * rho / (nv - 1)
    mMat = m * np.eye(ndof)

    q0 = np.zeros(ndof)
    q0[0::2] = np.arange(nv) * deltaL
    loadNode = int(np.argmin(np.abs(q0[0::2] - d)))
    loadDOF = 2 * loadNode + 1
    Fext = np.zeros(ndof)
    Fext[loadDOF] = -P

    # I leave the last node's horizontal coordinate free so the roller can slide.
    fixedIndex = np.array([0, 1, 2*nv - 1])
    freeIndex = np.setdiff1d(np.arange(ndof), fixedIndex)

    model = {
        'RodLength': RodLength, 'deltaL': deltaL,
        'EI': EI, 'EA': EA, 'm': m, 'mMat': mMat,
        'd': d, 'q0': q0, 'Fext': Fext,
        'loadNode': loadNode, 'loadDOF': loadDOF,
        'fixedIndex': fixedIndex, 'freeIndex': freeIndex,
    }
    return model


def objfun(q_guess, q_old, u_old, dt, tol, maximum_iter,
           m, mMat, EI, EA, Fext, deltaL, freeIndex):
    """I solve one implicit Euler step using only the free coordinates."""
    q_new = q_guess.copy()

    for iteration in range(1, maximum_iter + 1):
        Fb, Jb = getFb(q_new, EI, deltaL)
        Fs, Js = getFs(q_new, EA, deltaL)

        Fi = m * (q_new - q_old) / dt**2 - m * u_old / dt
        f = Fi - Fb - Fs - Fext
        J = mMat / dt**2 - Jb - Js

        f_free = f[freeIndex]
        error = np.linalg.norm(f_free)
        if not np.isfinite(error):
            return q_new, -1, iteration

        J_free = J[np.ix_(freeIndex, freeIndex)]
        q_new[freeIndex] -= np.linalg.solve(J_free, f_free)
        if error <= tol:
            return q_new, 1, iteration

    return q_new, -1, maximum_iter


def simulate(nv=50, dt=0.01, totalTime=1.0, plotShapes=False, P=2000.0):
    """I simulate the supported beam under the constant downward load P.

    Returns:
        t: recorded times, including the initial time.
        y_max: minimum node y-coordinate at each recorded time (signed).
        q_history: full node coordinates at each recorded time.
        newton_iterations: Newton iteration counts for completed time steps.

    The final simulated deflection magnitude is abs(y_max[-1]).
    """
    if dt <= 0 or totalTime <= 0:
        raise ValueError('dt and totalTime must be positive.')
    Nsteps = round(totalTime / dt)
    if Nsteps < 1 or not np.isclose(Nsteps * dt, totalTime):
        raise ValueError('totalTime must be a positive integer multiple of dt.')

    model = build_model(nv, P)
    q_old = model['q0'].copy()
    u_old = np.zeros_like(q_old)
    maximum_iter = 100
    tol = 1e-3 * model['EI'] / model['RodLength']**2

    t = np.arange(Nsteps + 1) * dt
    y_max = np.zeros(Nsteps + 1)
    q_history = np.zeros((Nsteps + 1, q_old.size))
    q_history[0] = q_old
    newton_iterations = np.zeros(Nsteps, dtype=int)

    for timeStep in range(1, Nsteps + 1):
        q_new, flag, iterations = objfun(
            q_old, q_old, u_old, dt, tol, maximum_iter,
            model['m'], model['mMat'], model['EI'], model['EA'],
            model['Fext'], model['deltaL'], model['freeIndex']
        )
        if flag == -1:
            raise RuntimeError(
                f'Newton did not converge at time step {timeStep}, P={P:g} N.'
            )

        u_old = (q_new - q_old) / dt
        q_old = q_new.copy()
        q_history[timeStep] = q_new
        y_max[timeStep] = np.min(q_new[1::2])
        newton_iterations[timeStep - 1] = iterations

        if plotShapes and timeStep % 10 == 0:
            plt.figure(1)
            plt.clf()
            plt.plot(q_new[0::2], q_new[1::2], 'o-')
            plt.title(f'P = {P:g} N, time = {t[timeStep]:.3f} s')
            plt.xlabel('x [m]')
            plt.ylabel('y [m]')
            plt.axis('equal')
            plt.draw()
            plt.pause(0.01)

    return t, y_max, q_history, newton_iterations


def euler_bernoulli_deflection(P, EI, RodLength=1.0, d=0.75):
    """I use Equation (6) to calculate the theoretical deflection magnitude."""
    load_values = np.asarray(P, dtype=float)
    c = min(d, RodLength - d)
    shape_term = RodLength**2 - c**2
    numerator = load_values * c * shape_term**1.5
    denominator = 9 * np.sqrt(3) * EI * RodLength
    predicted_deflection = numerator / denominator
    return predicted_deflection


def check_model():
    """I compare the default model with the checks on page 5 of the handout."""
    model = build_model(nv=50, P=2000.0)
    checks = [
        ('deltaL', 1 / 49, 1e-12),
        ('EI', 765.29, 1e-4),
        ('EA', 1.0556e7, 1e-4),
        ('m', 8.309e-3, 1e-4),
    ]
    for name, expected_value, rtol in checks:
        actual_value = model[name]
        matches_expected = np.isclose(actual_value, expected_value, rtol=rtol, atol=1e-12)
        if not matches_expected:
            raise AssertionError(f'Parameter check failed: {name}.')

    loaded_node = model['loadNode']
    loaded_x = model['q0'][2*loaded_node]
    number_free_dofs = model['freeIndex'].size
    assert model['loadNode'] == 37
    assert model['loadDOF'] == 75
    assert np.isclose(loaded_x, 37 / 49)
    assert np.array_equal(model['fixedIndex'], [0, 1, 99])
    assert number_free_dofs == 97
    assert np.count_nonzero(model['Fext']) == 1
    assert model['Fext'][75] == -2000.0

    print('Default Part 2 model checks passed:', flush=True)
    print(f"  deltaL = {model['deltaL']:.9f} m", flush=True)
    print(f"  EI = {model['EI']:.6f} N m^2", flush=True)
    print(f"  EA = {model['EA']:.6e} N", flush=True)
    print(f"  Mass per DOF = {model['m']:.9e} kg", flush=True)
    print(
        f"  Loaded node = {model['loadNode'] + 1} "
        f"(Python index {model['loadNode']}), y-DOF = {model['loadDOF']}",
        flush=True
    )
    print(f"  Initial load x = {loaded_x:.9f} m", flush=True)
    print(f"  Number of free DOFs = {number_free_dofs}", flush=True)
    return model


def run_part2():
    """I run Questions 6-11 and save the two required plots."""
    nv = 50
    dt = 0.01
    totalTime = 1.0
    model = check_model()

    # I use one 2000 N run for Questions 6, 7, and 8.
    print('\nQuestions 6-8: P = 2000 N', flush=True)
    small_load_run = simulate(nv, dt, totalTime, plotShapes=False, P=2000.0)
    time_small, y_small, positions_small, iterations_small = small_load_run
    final_positions_small = positions_small[-1]
    vertical_positions = final_positions_small[1::2]
    lowest_node = int(np.argmin(vertical_positions))
    lowest_node_x = final_positions_small[2*lowest_node]
    small_load_deflection = abs(y_small[-1])
    most_iterations_small = iterations_small.max()

    print(f'Question 6: simulated deflection = {small_load_deflection:.9f} m', flush=True)
    print(
        f'Question 7: maximum-deflection node x = '
        f'{lowest_node_x:.9f} m (Python node index {lowest_node})',
        flush=True
    )
    print(
        f'Maximum Newton iterations per time step: {most_iterations_small}',
        flush=True
    )

    # I reuse the 20000 N run to check the deflection, roller motion, and stretching.
    print('\nQuestions 9 and 11: P = 20000 N', flush=True)
    large_load_run = simulate(nv, dt, totalTime, plotShapes=False, P=20000.0)
    time_large, y_large, positions_large, iterations_large = large_load_run
    final_positions_large = positions_large[-1]
    large_load_deflection = abs(y_large[-1])
    most_iterations_large = iterations_large.max()
    roller_x = final_positions_large[-2]

    print(f'Question 9: simulated deflection = {large_load_deflection:.9f} m', flush=True)
    print(
        f'Maximum Newton iterations per time step: {most_iterations_large}',
        flush=True
    )
    print(f'Question 11: final roller x = {roller_x:.9f} m', flush=True)

    node_positions = final_positions_large.reshape(nv, 2)
    edge_vectors = np.diff(node_positions, axis=0)
    edge_lengths = np.linalg.norm(edge_vectors, axis=1)
    length_changes = edge_lengths - model['deltaL']
    largest_length_change = np.max(np.abs(length_changes))
    largest_strain = largest_length_change / model['deltaL']
    length_change_text = np.array2string(length_changes, precision=6)

    print('Segment length changes [m]:', flush=True)
    print(length_change_text, flush=True)
    print(f'Maximum absolute length change = {largest_length_change:.9e} m', flush=True)
    print(f'Maximum absolute axial strain = {largest_strain:.9e}', flush=True)

    # I start each load from the straight beam and keep the two runs already finished.
    print('\nQuestion 10: load sweep from 20 N to 20000 N', flush=True)
    plot_loads = np.geomspace(20.0, 20000.0, 17)
    answer_loads = np.array([1000.0, 2000.0, 4000.0, 8000.0])
    combined_loads = np.concatenate((plot_loads, answer_loads))
    loads = np.unique(combined_loads)
    simulations = {2000.0: small_load_run, 20000.0: large_load_run}
    simulated_deflections = np.zeros(loads.size)
    eb_deflections = euler_bernoulli_deflection(
        loads, model['EI'], model['RodLength'], model['d']
    )

    for k, P in enumerate(loads):
        print(f'  P = {P:.6g} N', flush=True)
        if P not in simulations:
            load_run = simulate(nv, dt, totalTime, plotShapes=False, P=P)
            simulations[P] = load_run

        load_run = simulations[P]
        deflection_history = load_run[1]
        final_deflection = abs(deflection_history[-1])
        simulated_deflections[k] = final_deflection

    deflection_differences = eb_deflections - simulated_deflections
    relative_differences = deflection_differences / eb_deflections
    percent_differences = 100 * relative_differences

    # I print the four answer-choice loads separately so I can compare their errors.
    print('\nLoad [N]   Simulated [m]   EB [m]         e(P)', flush=True)
    for P in answer_loads:
        matching_indices = np.flatnonzero(loads == P)
        load_index = int(matching_indices[0])
        simulated_value = simulated_deflections[load_index]
        eb_value = eb_deflections[load_index]
        relative_difference = relative_differences[load_index]
        print(
            f'{P:8.0f}   {simulated_value:.9f}     '
            f'{eb_value:.9f}   {relative_difference:.6%}',
            flush=True
        )

    # I plot the signed downward displacement for Question 8.
    time_figure, time_axis = plt.subplots()
    time_axis.plot(time_small, y_small, '.-', markersize=3)
    time_axis.set_xlabel('Time [s]')
    time_axis.set_ylabel('y_max [m]')
    time_axis.set_title('Question 8: P = 2000 N')
    time_axis.grid(True, alpha=0.3)
    time_figure.tight_layout()

    # I compare the simulated deflection with Equation (6) for Question 10.
    load_figure, load_axes = plt.subplots(1, 2, figsize=(11, 4))
    load_axes[0].plot(loads, simulated_deflections, 'o-', label='Simulation')
    load_axes[0].plot(loads, eb_deflections, '--', label='Euler-Bernoulli, d = 0.75 m')
    load_axes[0].set_xlabel('Load P [N]')
    load_axes[0].set_ylabel('Deflection magnitude [m]')
    load_axes[0].set_title('Question 10: deflection versus load')
    load_axes[0].legend()
    load_axes[1].plot(loads, percent_differences, 'o-')
    load_axes[1].axhline(10, color='tab:red', linestyle='--', label='10%')
    load_axes[1].set_xlabel('Load P [N]')
    load_axes[1].set_ylabel('Relative difference e(P) [%]')
    load_axes[1].set_title('Question 10: relative difference')
    load_axes[1].legend()
    for axis in load_axes:
        axis.grid(True, alpha=0.3)
    load_figure.tight_layout()

    # I save both plots beside the code so I can inspect them after the run.
    output_folder = Path(__file__).resolve().parent
    time_plot_path = output_folder / 'question8_ymax_vs_time.png'
    load_plot_path = output_folder / 'question10_deflection_vs_load.png'
    time_figure.savefig(time_plot_path, dpi=150)
    load_figure.savefig(load_plot_path, dpi=150)
    print(f'\nSaved {time_plot_path.name} and {load_plot_path.name}.', flush=True)
    plt.show()


if __name__ == '__main__':
    run_part2()
