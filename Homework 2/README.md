# Homework 2

This code simulates a beam falling in a viscous fluid and a simply supported beam under a point load.

## Files

- `Homework2.py`: the main file. It runs Questions 1-11.
- `main_falling_beam_n_nodes.py`: the falling-beam simulator and runs for Questions 1-5, adapted from the course starter with the same name.
- `main_supported_beam_n_nodes.py`: the supported-beam simulator, Euler-Bernoulli comparison, and runs for Questions 6-11. I adapted the falling-beam code using the Part 2 instructions.
- `gradEs.py`: the course-provided stretching-energy gradient.
- `hessEs.py`: the course-provided stretching-energy Hessian.
- `gradEb.py`: the course-provided bending-energy gradient.
- `hessEb.py`: the course-provided bending-energy Hessian. I added the missing import of `crossMat`.
- `crossMat.py`: the course-provided cross-product matrix helper.
- `README.md`: the file descriptions and run instructions.
- `question8_ymax_vs_time.png`: the Question 8 plot, saved when the code runs.
- `question10_deflection_vs_load.png`: the Question 10 deflection and relative-difference plots, saved when the code runs.

## How to run

You need Python 3, NumPy, and Matplotlib. Install the packages if needed:

```bash
python3 -m pip install numpy matplotlib
```

Keep all the Python files in this folder. From the folder containing the code, run:

```bash
python3 Homework2.py
```

The script prints the simulation results, saves the two plot files in this folder, and displays the plots. A complete run takes a few minutes. Close the plot windows when finished.
Use `python` instead of `python3` if that is the command on your computer.

To run one part on its own:

```bash
python3 main_falling_beam_n_nodes.py
python3 main_supported_beam_n_nodes.py
```

## About the code

Both parts use implicit Euler and Newton's method. For Part 1, I change the viscosity, sphere radii, simulation time, and node count between questions. For Part 2, I use the aluminum tube geometry, a downward point load, and the pin and roller supports. The Newton solve uses only the free coordinates.

In Part 2, `y_max` is the minimum node y-coordinate at each time step. The final deflection magnitude is `abs(y_max[-1])`. Equation (6) is evaluated separately by `euler_bernoulli_deflection`.

The equations, parameters, and analytical checks come from the Homework 2 handout, `HW2_2026.pdf`, and Sections 4.3-4.4 of the course notes. The falling-beam starter and the five helper files listed above come from the course modules. The derivative formulas and `crossMat` implementation are unchanged; `hessEb.py` only has the import noted above added. The supported-beam version retains the starter's elastic-force assembly and implicit Euler structure, with the changes required in Part 2.

The falling-beam starter uses `g = 9.81`, while the handout lists `9.8`. I kept the starter's value; this small difference does not change the multiple-choice answers.

Note: AI was used to assist with writing Homework2.py and the README. Course module files gradEs.py, gradEb.py, hessEs.py, hessEb.py, and crossMat.py were used to assist with creating the code.
