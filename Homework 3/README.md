# Homework 3

This code compares a straight cantilever under gravity with Euler-Bernoulli beam theory and simulates the deformation of a naturally curved rod.

## Files

- `Homework3.py` is the main file. It runs Questions 1-11.
- `main_discrete_elastic_rods.py` is the course DER starter adapted to run the straight and curved cases.
- `der_functions.py` contains the course functions for parallel transport, material frames, and elastic forces. I grouped the bending derivative calculations into one batch.
- `rotateAxisAngle.py` rotates a vector about an axis.
- `computekappa.py` calculates the two material curvature components at a joint.
- `gradEs_hessEs.py` calculates the stretching energy gradient and Hessian.
- `gradEb_hessEb.py` calculates the bending energy gradient and Hessian.
- `gradEt_hessEt.py` calculates the twisting energy gradient and Hessian.
- `requirements.txt` lists the Python packages.
- `README.md` describes the files and explains how to run the code.

## How to run

You need Python 3, NumPy, SciPy, and Matplotlib. Install the packages if needed.

```bash
python3 -m pip install -r requirements.txt
```

Keep all the Python files in this folder. From the folder containing the code, run the main script.

```bash
python3 Homework3.py
```

The script prints the results for all 11 questions and reports how much the measured quantities change over the final second of each simulation. Use `python` instead of `python3` if that is the command on your computer.

## About the code

Both parts use implicit Euler and Newton's method with the first seven degrees of freedom fixed. For Part 1, I set the straight rod's edge spacing using the free span and use the full discretized rod length for mass. I vary the node count, Young's modulus, and gravity between the questions. The beam theory deflection is evaluated separately in `Homework3.py`.

In Part 2, I use the starter's curved geometry and compute its natural curvature from the initial material frames. I use the prescribed arc length for mass and the chord lengths for the rest geometry. For Question 11, I set gravity and natural curvature to zero and track the end-to-end distance as the same initial arc straightens. Question 10 compares the edge twist angles of the straight and curved rods.

I tightened the starter's Newton residual tolerance to resolve the mesh refinement trend. Each case runs for 10 seconds and records states at 0.1-second intervals. If Newton's method fails to converge over an interval, the solver retries it as two smaller steps.

The equations and parameters come from the Homework 3 handout and Chapters 7-8 of the course notes. `main_discrete_elastic_rods.py` and `der_functions.py` come from the course modules. I wrote compatible versions of the five appendix helpers to supply the functions called by `der_functions.py`.

**Note.** AI was used to assist with writing Homework3.py, adapting the starter code, and writing the appendix helpers and README. Course module files main_discrete_elastic_rods.py and der_functions.py were used to assist with creating the code.
