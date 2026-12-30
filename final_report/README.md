# Bending Robotic Fingers Around Objects

MAE 263F final project by Firat Taxpulat, UCLA, Fall 2026.

This project uses planar discrete elastic rods to model two flexible fingers gripping a rigid circle or rounded square. It compares the first tested clamp travel that can balance the object's weight at release. The model does not simulate post-release motion.

## Reports and presentation

- [Project proposal](https://github.com/ftaxpulat-web/mae-263f/blob/main/Project/Proposal.pdf)
- [Midterm progress report](https://github.com/ftaxpulat-web/mae-263f/blob/main/midterm_report/MidtermReport.pdf)
- [Final report](https://github.com/ftaxpulat-web/mae-263f/blob/main/final_report/FinalReport.pdf)
- [Presentation slides](https://github.com/ftaxpulat-web/mae-263f/blob/main/final_report/Presentation.pdf)

## Run the simulations

Run the following commands from the repository root with Python 3.

    python3 -m pip install -r final_report/simulation/requirements.txt
    python3 final_report/simulation/run_grip_case.py
    python3 final_report/simulation/run_grip_case.py --modulus 5 --friction 0.2

The first case reproduces the presentation's 10 MPa comparison at a friction coefficient of 0.4. The second reproduces the reversal with softer fingers and lower friction. Each run prints the first passing closure for both shapes and the force balance at the requested closure.

To reproduce the full report sweep and the mesh and contact-penalty checks:

    python3 final_report/simulation/simulate_final.py

This writes the CSV, JSON summary, and curved-contact figures into the simulation directory. Add the flag --skip-refinement for a quicker main sweep.

To rerun the straight-finger and flat-sided release benchmarks and regenerate the beam comparison figure:

    python3 final_report/simulation/verify_midterm.py
    python3 final_report/simulation/make_beam_figure.py

To regenerate the two presentation clips, install FFmpeg and make sure it is on your PATH:

    python3 final_report/simulation/make_animations.py

The run creates closure.mp4 and force_balance.mp4. Add --gif if you also want animated GIFs. The submitted PDF slides show stills from the clips.

## Acknowledgments

Note: AI was used to assist with writing the simulation code and README.

The planar rod model uses the stretching and bending equations from the MAE 263F course notes, *Discrete Simulation of Slender Structures*. [`verify_midterm.py`](simulation/verify_midterm.py) is the midterm project's `simulate.py` under a new name. It applies the course's predictor–corrector contact idea to the wall test and uses backward Euler for the flat-sided release test.
