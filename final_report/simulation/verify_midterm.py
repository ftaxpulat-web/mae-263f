"""MAE 263F planar discrete-rod and two-contact verification fixtures.

Run ``python simulate.py`` with NumPy, SciPy and Matplotlib. All mechanics use
SI units. Verification notes are printed and saved to verification.txt.
"""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import root


L = 0.060  # effective free length (m)
RADIUS = 0.002  # assumed circular rod radius (m)
AREA = np.pi * RADIUS**2
I = np.pi * RADIUS**4 / 4
MODULI_MPA = (5, 10, 20)
FRICTION_VALUES = (0.2, 0.4, 0.6)
ELEMENTS = 32  # physical segments downstream of the clamp, excludes ghost
GAP = 0.001  # initial fingertip-to-wall gap (m)
CLOSURE = 0.004  # per finger (m)
MASS = 0.001  # kg
GRAVITY = 9.81  # m/s^2
DT = 0.00025  # s
DURATION = 0.050  # s
OUT = Path(__file__).resolve().parent


def rot90(vectors):
    """Counterclockwise in the modeled (axial, outward) plane."""
    return np.column_stack((-vectors[:, 1], vectors[:, 0]))


class PlanarRod:
    """Straight reference rod, with a fixed ghost edge to impose the tangent."""

    def __init__(self, modulus, elements):
        self.EA = modulus * AREA
        self.EI = modulus * I
        self.h = L / elements
        self.q0 = np.column_stack((self.h * np.arange(-1, elements + 1),
                                   np.zeros(elements + 2)))
        self.dual_length = np.full(elements, self.h)
        # The first physical edge direction is sampled at h/2 from the clamp.
        # The fixed tangent is imposed at the clamp itself, leaving a half cell.
        self.dual_length[0] = self.h / 2

    def energy_gradient(self, q):
        """Return elastic energy and its analytic gradient in nodal coordinates."""
        edges = np.diff(q, axis=0)
        l2 = np.einsum("ij,ij->i", edges, edges)
        lengths = np.sqrt(l2)
        extension = lengths - self.h
        stretch = 0.5 * self.EA / self.h * np.dot(extension, extension)
        edge_gradient = (self.EA / self.h * extension / lengths)[:, None] * edges

        p, d = edges[:-1], edges[1:]
        cross = p[:, 0] * d[:, 1] - p[:, 1] * d[:, 0]
        dot = np.einsum("ij,ij->i", p, d)
        phi = np.arctan2(cross, dot)
        tangent_half_phi = np.tan(0.5 * phi)
        kappa = 2 * tangent_half_phi
        bend = 0.5 * self.EI * np.sum(kappa**2 / self.dual_length)
        dU_dphi = (self.EI / self.dual_length) * kappa * (1 + tangent_half_phi**2)
        edge_gradient[:-1] -= (dU_dphi / l2[:-1])[:, None] * rot90(p)
        edge_gradient[1:] += (dU_dphi / l2[1:])[:, None] * rot90(d)

        grad = np.zeros_like(q)
        grad[:-1] -= edge_gradient
        grad[1:] += edge_gradient
        return stretch + bend, grad

    def equilibrium(self, tip_outward=None, tip_force=0.0):
        """Balance free nodal forces with a prescribed tip displacement or load."""
        q = self.q0.copy()
        if tip_outward is None and tip_force == 0:
            # The stress-free straight rod is the free, unloaded equilibrium.
            return q, 0.0, 0.0
        applied = np.zeros_like(q)
        applied[-1, 1] = tip_force
        free = np.ones(q.shape, dtype=bool)
        free[:2] = False  # ghost origin and physical root are both prescribed
        if tip_outward is not None:
            q[-1, 1] = tip_outward
            free[-1, 1] = False
        # A cubic cantilever profile seeds the nonlinear solve. It is not used
        # in the residual, the force calculation, or acceptance of a result.
        s = self.q0[2:, 0] / L
        amplitude = (tip_outward if tip_outward is not None
                     else tip_force * L**3 / (3 * self.EI))
        q[2:, 1] = amplitude * 0.5 * s**2 * (3 - s)

        def residual(x):
            q[free] = x
            _, grad = self.energy_gradient(q)
            return (grad - applied)[free]

        result = root(residual, q[free], method="hybr", options={"xtol": 1e-11})
        residual_inf = float(np.linalg.norm(residual(result.x), np.inf))
        if residual_inf > 2e-9 or not np.isfinite(residual_inf):
            raise RuntimeError(f"Rod force balance failed: {result.message}; "
                               f"max residual={residual_inf:.3e} N")
        _, grad = self.energy_gradient(q)
        return q, float(grad[-1, 1] - tip_force), residual_inf

    def press(self, approach):
        """Test free contact, then constrain tip transverse DOF when needed."""
        free_q, _, _ = self.equilibrium()
        free_gap = GAP - approach + free_q[-1, 1]
        if free_gap >= 0:
            return 0.0, 0.0
        q, normal, residual = self.equilibrium(tip_outward=approach - GAP)
        assert normal >= 0 and abs(GAP - approach + q[-1, 1]) < 1e-12
        return normal, residual


def release(normal, mu, dt):
    """A resting or downward-sliding object under gravity, with fixed squeeze."""
    steps = round(DURATION / dt)
    assert np.isclose(steps * dt, DURATION)
    t = np.arange(steps + 1) * dt
    speed = np.zeros(steps + 1)
    displacement = np.zeros(steps + 1)
    capacity = 2 * mu * normal
    weight = MASS * GRAVITY
    for n in range(steps):
        # Set the new velocity to zero in the backward-Euler force balance.
        # This is the upward force that would be required for sticking.
        required_for_stick = weight + MASS * speed[n] / dt
        if required_for_stick <= capacity:
            speed[n + 1] = 0.0
        else:
            # During downward slip, friction has its full upward magnitude.
            speed[n + 1] = speed[n] + dt * (GRAVITY - capacity / MASS)
        # Backward Euler evaluates the position rate at the new speed.
        displacement[n + 1] = displacement[n] + dt * speed[n + 1]
    return t, displacement, speed


def main():
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                         "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False})
    colors = {5: "#007C8A", 10: "#CC5726", 20: "#223A70"}
    styles = {5: "-.", 10: "--", 20: "-"}
    cases = {}
    approaches = np.linspace(0, CLOSURE, 81)
    fig, ax = plt.subplots(figsize=(3.40, 2.05), layout="constrained")
    print(f"Single-finger verification ({ELEMENTS} physical segments plus ghost)")
    for E_mpa in MODULI_MPA:
        rod = PlanarRod(E_mpa * 1e6, ELEMENTS)
        stiffness = 3 * rod.EI / L**3
        normal, residuals = np.array([rod.press(u) for u in approaches]).T
        theory = stiffness * np.maximum(approaches - GAP, 0.0)
        normal_error = np.max(np.abs(normal - theory))
        max_normal_relerr = np.max(np.abs((normal[theory > 0]
                                           - theory[theory > 0]) / theory[theory > 0]))
        target = 0.0015
        load = stiffness * target
        q, _, force_residual = rod.equilibrium(tip_force=load)
        tip_error = abs(q[-1, 1] - target)
        assert max_normal_relerr < 0.01 and tip_error / target < 0.01
        assert np.all(normal[approaches <= GAP] == 0.0)
        N = normal[-1]
        cases[E_mpa] = (N, MASS * GRAVITY / (2 * N))
        print(f"E={E_mpa:2} MPa, k={stiffness:.9f} N/m, N={N*1e3:.9f} mN, "
              f"N_BE={theory[-1]*1e3:.9f} mN, max normal error={normal_error*1e6:.6f} uN, "
              f"max rel normal error={max_normal_relerr*100:.6f}%, "
              f"max press residual={max(residuals):.3e} N, "
              f"tip load={load*1e3:.9f} mN, tip={q[-1,1]*1e3:.9f} mm, "
              f"tip error={tip_error*1e6:.6f} um ({tip_error/target*100:.6f}%), "
              f"load residual={force_residual:.3e} N, mu*={cases[E_mpa][1]:.9f}")
        ax.plot(1e3 * approaches, 1e3 * normal, styles[E_mpa], color=colors[E_mpa],
                linewidth=1.6, label=f"$E={E_mpa}$ MPa")
    ax.axvline(1e3 * GAP, color="#8F969F", linewidth=0.9, linestyle=":")
    ax.set(xlabel="Base approach per finger (mm)", ylabel="Tip normal force (mN)",
           xlim=(0.0, 4.05), ylim=(-0.35, 11.1))
    ax.grid(axis="y", color="#E1E3E7", linewidth=0.55)
    ax.legend(frameon=True, framealpha=1, edgecolor="none", loc="upper left")
    fig.savefig(OUT / "pressing.pdf")
    plt.close(fig)

    print("\nSpatial refinement (E=10 MPa)")
    for segments in (8, 16, 32, 64):
        rod = PlanarRod(10e6, segments)
        stiffness = 3 * rod.EI / L**3
        N_small, _ = rod.press(GAP + 0.0001)
        N_full, _ = rod.press(CLOSURE)
        print(f"{segments:2} segments: N at 0.1 mm deflection={N_small*1e3:.9f} mN "
              f"(signed diff from theory {(N_small/(stiffness*0.0001)-1)*100:+.6f}%), "
              f"N at 3 mm deflection={N_full*1e3:.9f} mN")

    fig, ax = plt.subplots(figsize=(3.40, 2.15), layout="constrained")
    plotted = {(10, 0.6): ("#CC5726", "-."), (20, 0.4): ("#223A70", "--"),
               (20, 0.6): ("#007C8A", "-")}
    print("\nTwo-finger release verification")
    print("E (MPa)  mu  capacity (mN)  status   z(50ms) (mm)   error (um)")
    largest_errors = [0.0, 0.0, 0.0]
    for E_mpa, (N, _) in cases.items():
        for mu in FRICTION_VALUES:
            acceleration = max(0.0, GRAVITY - 2 * mu * N / MASS)
            for index, dt in enumerate((DT, DT / 2, DT / 4)):
                t, z, v = release(N, mu, dt)
                z_exact = 0.5 * acceleration * t**2
                error = np.max(np.abs(z - z_exact))
                largest_errors[index] = max(largest_errors[index], error)
                assert np.allclose(v, acceleration * t, atol=1e-13)
                assert (z[-1] < 1e-12) == (acceleration == 0.0)
                if index == 0:
                    print(f"{E_mpa:7}  {mu:.1f}    {2*mu*N*1e3:8.4f}    "
                          f"{'HOLD' if acceleration == 0.0 else 'SLIP':4}      "
                          f"{z[-1]*1e3:8.4f}      {error*1e6:8.4f}")
                    if (E_mpa, mu) in plotted:
                        color, style = plotted[E_mpa, mu]
                        label = f"{E_mpa} MPa, $\\mu={mu:.1f}$"
                        ax.plot(t * 1e3, z * 1e3, style, color=color, linewidth=1.6,
                                label=label)
    ax.set(xlabel="Time after support removal (ms)",
           ylabel="Downward displacement (mm)", ylim=(-0.15, 4.68))
    ax.grid(axis="y", color="#E1E3E7", linewidth=0.55)
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(OUT / "slip.pdf")
    plt.close(fig)
    print("\nMax position error (um) for dt=0.25 / 0.125 / 0.0625 ms:",
          ", ".join(f"{x*1e6:.6f}" for x in largest_errors))
    np.testing.assert_allclose(np.array(largest_errors[1:]),
                               np.array(largest_errors[:-1]) / 2,
                               rtol=1e-7, atol=1e-14)


if __name__ == "__main__":
    captured = StringIO()
    with redirect_stdout(captured):
        main()
    verification = captured.getvalue()
    print(verification, end="")
    (OUT / "verification.txt").write_text(verification, encoding="utf-8")
