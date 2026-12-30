# Homework 4

I used the mesh in Question 1 to count the edges and hinges. For Questions 2–8, I checked the bending energy gradient of a single hinge by changing one coordinate at a time and comparing the result with the analytical gradient.

## How to run

Run these commands from the repository root with Python 3 installed.

```bash
cd "Homework 4"
python3 -m pip install -r requirements.txt
python3 Homework4.py
```

## Results

`Homework4.py` prints the results for Questions 1–8 in the terminal.

- **Question 1** lists the 16 edges and 8 hinges in the mesh of 8 triangles.
- **Question 2** gives the initial hinge angle of −45° and bending energy of 0.308425 J.
- **Questions 3–6** show how the energy changes when I increase each of the four nodes’ x, y, and z coordinates by 0.01 m, one at a time. Each calculation starts from the original hinge.
- **Questions 7 and 8** compare the forward difference estimate of the gradient with the analytical gradient. The largest absolute difference between corresponding components was 0.004973 N.

## Acknowledgments

I used the supplied `shell_functions.py` and `gradEb_hessEb_Shell.py` without modifying them. I added `gradEs_hessEs_Shell.py` using Chapter 9 and Appendix C of the course notes because `shell_functions.py` imports it. I used Chapters 6 and 11 for the written answers to Questions 9–11.

I used AI to help me write `Homework4.py`, `gradEs_hessEs_Shell.py`, the written answers, and this README.
