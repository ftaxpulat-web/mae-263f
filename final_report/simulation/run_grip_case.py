"""Run a case from the MAE 263F final presentation and print the force balance.

Examples:
    python run_grip_case.py
    python run_grip_case.py --modulus 5 --friction 0.2
    python run_grip_case.py --modulus 20 --friction 0.4 --closure 9

Closure is in mm per finger, Young's modulus in MPa, and friction is unitless.
The classification is for the instant of release, not a simulated drop.
"""
import argparse
from pathlib import Path
import sys

import numpy as np

# The package contains the model beside this file. This also allows running
# from the presentation subdirectory while the working files are separate.
if not (Path(__file__).resolve().parent / "simulate_final.py").is_file():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from simulate_final import SHAPES, WEIGHT, first_hold, release_status, sweep

STATUS = {-1: "slips downward", 0: "can stay at rest", 1: "moves upward"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modulus", type=float, default=10, help="Young's modulus in MPa")
    parser.add_argument("--friction", type=float, default=0.4, help="Coulomb friction coefficient")
    parser.add_argument("--closure", type=float, default=15.0,
                        help="Closure at which to display forces, in mm per finger")
    args = parser.parse_args()
    if not np.isfinite(args.modulus) or not 5 <= args.modulus <= 20:
        parser.error("Use a modulus in the project range, 5–20 MPa.")
    if not np.isfinite(args.friction) or not 0 <= args.friction <= 0.8:
        parser.error("Use a friction coefficient in the project range, 0–0.8.")
    if not np.isfinite(args.closure) or not 0 <= args.closure <= 15:
        parser.error("Use a closure in the project range, 0–15 mm.")
    shown_u = round(args.closure, 1)
    grid = np.round(np.linspace(0.0, 15.0, 151), 1)
    i = int(round(10 * shown_u))

    print(f"E = {args.modulus:g} MPa, mu = {args.friction:g}, weight = {1000*WEIGHT:.2f} mN")
    for shape in SHAPES:
        # Same continuation solver and 0.1 mm grid used for the written report.
        _, values = sweep(args.modulus, shape, approaches=grid)
        u_star = first_hold(values, args.friction)
        _, normal, friction_per_mu, *_ = values[i]
        friction_capacity = args.friction * friction_per_mu
        lower = normal - friction_capacity
        upper = normal + friction_capacity
        outcome = int(release_status(normal, friction_per_mu, args.friction))
        threshold = "none on this grid" if u_star is None else f"{u_star:.1f} mm"
        print(f"\n{shape.capitalize()}: first admissible closure = {threshold}")
        print(f"At u = {shown_u:.1f} mm per finger:")
        print(f"  Upward normal contribution: {1000*normal:7.2f} mN")
        print(f"  Vertical friction capacity: {1000*friction_capacity:7.2f} mN")
        print(f"  Available upward force:     {1000*lower:7.2f} to {1000*upper:.2f} mN")
        print(f"  At release: {STATUS[outcome]}")


if __name__ == "__main__":
    main()
