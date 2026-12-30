"""MAE 263F, Fall 2026 - MS Comprehensive Exam
Firat Taxpulat
"""

# Acknowledgements
# I started with NewmarkBetaAssignment_template.py from MAE 263F on BruinLearn
# and left main() unchanged. I used AI to help me write the code. I used the
# equations in the assignment handout (MSComp_2026.pdf) to calculate the ball's
# position, velocity, and energy.

import argparse

import numpy as np
import matplotlib
matplotlib.use('Agg')  # save figures without opening a window
import matplotlib.pyplot as plt


def simulate(method, m, k, b, g, dt, T, beta, gamma):
    """
    Simulate the ball from y(0) = 0, v(0) = 0 with method 'euler' (implicit Euler) or
    'newmark' (Newmark-Beta with beta, gamma; ignored for 'euler'). Solve each time step
    with the Newton-Raphson method.
    Returns numpy arrays t, y, v, E of length n + 1, with n = round(T / dt) and t[i] = i * dt,
    where E is the total energy (Eq. 2 of the handout).
    """
    if m <= 0 or dt <= 0 or T < 0:
        raise ValueError("Use m > 0, dt > 0, and T >= 0.")

    # The Newton unknown is d = y_next - y_pred. The predictor stays fixed
    # during the solve, so differentiating with respect to d or y_next is the same.
    if method == 'euler':
        da_dd = 1.0 / dt**2
        dv_dd = 1.0 / dt
    elif method == 'newmark':
        if beta <= 0:
            raise ValueError("This implicit Newmark update requires beta > 0.")
        da_dd = 1.0 / (beta * dt**2)
        dv_dd = gamma / (beta * dt)
    else:
        raise ValueError("Use 'euler' or 'newmark'.")

    n = round(T / dt)
    t = np.arange(n + 1) * dt
    y = np.zeros(n + 1)
    v = np.zeros(n + 1)
    a = (-k * y[0] - b * v[0] - m * g) / m
    J = m * da_dd + k + b * dv_dd

    for i in range(n):
        y_pred = y[i] + dt * v[i]
        v_pred = v[i]
        if method == 'newmark':
            y_pred += dt**2 * (0.5 - beta) * a
            v_pred += dt * (1.0 - gamma) * a

        # Keeping d separate avoids subtracting two nearly equal positions
        # when calculating acceleration. Newton needs one correction here
        # because the spring and drag forces are linear.
        d = 0.0
        for _ in range(10):
            y_next = y_pred + d
            v_next = v_pred + dv_dd * d
            a_next = da_dd * d
            f = m * a_next + k * y_next + b * v_next + m * g
            scale = max(1.0, abs(m * a_next), abs(k * y_next),
                        abs(b * v_next), abs(m * g))
            if abs(f) <= 1e-12 * scale:
                break
            d -= f / J
        else:
            raise RuntimeError(f"Newton iteration failed at step {i + 1}.")

        y[i + 1] = y_next
        v[i + 1] = v_next
        a = a_next

    # Gravitational potential energy is zero at the release position.
    E = 0.5 * m * v**2 + 0.5 * k * y**2 + m * g * y
    return t, y, v, E


def main():
    # Do not change main(): it reads the options, calls simulate(), prints one line, and saves the figure.
    p = argparse.ArgumentParser(description='Ball on a spring under gravity: implicit Euler vs. Newmark-Beta.')
    p.add_argument('--method', choices=['euler', 'newmark'], default='newmark')
    p.add_argument('--m', type=float, default=1.0, help='mass [kg]')
    p.add_argument('--k', type=float, default=10.0, help='spring stiffness [N/m]')
    p.add_argument('--b', type=float, default=0.0, help='viscous drag coefficient [N s/m]')
    p.add_argument('--g', type=float, default=9.81, help='gravity [m/s^2]')
    p.add_argument('--dt', type=float, default=0.01, help='time step [s]')
    p.add_argument('--T', type=float, default=20.0, help='total time [s]')
    p.add_argument('--beta', type=float, default=0.25)
    p.add_argument('--gamma', type=float, default=0.5)
    args = p.parse_args()

    t, y, v, E = simulate(args.method, args.m, args.k, args.b, args.g, args.dt, args.T, args.beta, args.gamma)

    print(f'method={args.method} m={args.m:g} k={args.k:g} b={args.b:g} dt={args.dt:g} T={args.T:g} '
          f'y_final={y[-1]:.6g} v_final={v[-1]:.6g} E_initial={E[0]:.6g} E_final={E[-1]:.6g}')

    fig, ax = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
    ax[0].plot(t, y, label=args.method)
    if args.b == 0:  # exact solution (see the handout)
        if args.k == 0:
            y_exact = -0.5 * args.g * t**2
        else:
            y_exact = -args.m * args.g / args.k * (1.0 - np.cos(np.sqrt(args.k / args.m) * t))
        ax[0].plot(t, y_exact, 'k--', label='exact')
    ax[0].set_ylabel('y [m]')
    ax[0].legend()
    ax[1].plot(t, E)
    ax[1].set_xlabel('t [s]')
    ax[1].set_ylabel('E [J]')
    fig.suptitle(f'{args.method}: m={args.m:g}, k={args.k:g}, b={args.b:g}, dt={args.dt:g}')
    fig.tight_layout()
    if args.method == 'euler':
        fname = f'euler_k{args.k:g}_b{args.b:g}_dt{args.dt:g}.png'
    else:
        fname = f'newmark_beta{args.beta:g}_gamma{args.gamma:g}_k{args.k:g}_b{args.b:g}_dt{args.dt:g}.png'
    fig.savefig(fname, dpi=150)
    print(f'saved {fname}')


if __name__ == '__main__':
    main()
