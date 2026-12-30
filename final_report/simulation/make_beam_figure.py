"""Plot the straight-rod force benchmark with report-style axis labels."""
from pathlib import Path
import numpy as np
from matplotlib import pyplot as plt
from verify_midterm import PlanarRod, CLOSURE, ELEMENTS, GAP, L, MODULI_MPA

root = Path(__file__).resolve().parent
plt.rcParams.update({"font.size":8.3,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
u = np.linspace(0, CLOSURE, 81)
fig, ax = plt.subplots(figsize=(3.43, 2.18), layout="constrained")
for modulus, color, style in zip(MODULI_MPA, ["#177F81", "#A64725", "#263F75"], ["-.", "--", "-"]):
    rod = PlanarRod(modulus*1e6, ELEMENTS)
    force = np.array([rod.press(v)[0] for v in u])
    ax.plot(1000*u, 1000*force, style, lw=1.5, color=color, label=f"DER, E = {modulus} MPa")
    ref = 3*rod.EI/L**3*np.maximum(u-GAP,0)
    ax.plot(1000*u[::10], 1000*ref[::10], 'o', ms=2.6, mfc='white', mec=color, mew=0.7,
            label="Beam theory (markers)" if modulus == MODULI_MPA[0] else None)
ax.set(xlabel="Clamp motion, $u$ [mm]",ylabel="Tip normal force, $N$ [mN]")
ax.grid(axis="y",alpha=.22)
ax.legend(loc="upper left",fontsize=7.3,framealpha=1,edgecolor="none")
fig.savefig(root/"beam_verification.pdf")
