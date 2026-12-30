# MAE 263F

## Bending Robotic Fingers Around Objects

- [Project proposal](https://github.com/ftaxpulat-web/mae-263f/blob/main/Project/Proposal.pdf)
- [Midterm progress report](https://github.com/ftaxpulat-web/mae-263f/blob/main/midterm_report/MidtermReport.pdf)
- [Final report](https://github.com/ftaxpulat-web/mae-263f/blob/main/final_report/FinalReport.pdf)
- [Presentation slides](https://github.com/ftaxpulat-web/mae-263f/blob/main/final_report/Presentation.pdf)

## Run the simulations

From the repository root, install the dependencies and run the two cases from the presentation.

```bash
python3 -m pip install -r final_report/simulation/requirements.txt
python3 final_report/simulation/run_grip_case.py
python3 final_report/simulation/run_grip_case.py --modulus 5 --friction 0.2
```

The [final project README](final_report/README.md) explains how to reproduce the full set of results, run the verification tests, and generate both animations.
