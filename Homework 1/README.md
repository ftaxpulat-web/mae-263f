# Homework 1

This code simulates masses connected by springs and dampers for the homework problems.

## Files

* `Homework1.py`: the simulation code and runs for Questions 1–11.
* `question10_explicit_euler.png`: the plot for Question 10, including a closer view of the first 10 seconds for Question 11.

## How to run

You need Python 3, NumPy, and Matplotlib. Install the packages if needed:

```bash
python3 -m pip install numpy matplotlib
```

From the folder containing the code, run:

```bash
python3 Homework1.py
```

The script prints the results for all 11 questions and saves the plot in the same folder.
Use `python` instead of `python3` if that is the command on your computer.

## About the code

Questions 1–9 use implicit Euler. Questions 10 and 11 use explicit Euler.

The spring, damper, and Euler functions are at the top of the file. The question runners set the parameters and run the simulations. Node 0 is the fixed wall; the other nodes are the moving masses.

The equations and question parameters come from the course handout, `HW1_2026.pdf`.


Note: AI was used to assist with writing Homework1.py and the README.
Course module files newton1d.py, newton2d.py, massspringdamper.py,
massspringdamper_multi.py, gradEs.py, and hessEs.py were used to assist
with creating the code.

