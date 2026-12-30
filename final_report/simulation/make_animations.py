"""Render the actual planar DER equilibria and static release check.

Requires NumPy, SciPy, Matplotlib, and FFmpeg on PATH.
Run: python make_animations.py [--gif]
Place simulate_final.py in the same directory or in its parent folder.
"""
import argparse
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib.animation import FFMpegWriter
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch, Patch
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
if not (HERE / "simulate_final.py").exists():
    sys.path.insert(0, str(HERE.parent))
from simulate_final import APPROACH_MM, SHAPES, WEIGHT, first_hold, release_status, sweep

E_MPA = 10
MU = 0.4
FPS = 15
DPI = 100
INK = "#202831"
MUTED = "#626c76"
GRID = "#e3e8ec"
CIRCLE = "#356880"
SQUARE = "#39766c"
CONTACT = "#b54b2b"
WEIGHT_COLOR = "#8e3f30"
PANEL_COLOR = {"circle": CIRCLE, "rounded square": SQUARE}
TITLE = {"circle": "Circle", "rounded square": "Rounded square"}


def figure():
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 7.2), dpi=DPI)
    fig.subplots_adjust(left=.095, right=.967, top=.80, bottom=.205, wspace=.22)
    return fig, axes


def style_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_color("#acb7bf")
    ax.tick_params(colors=MUTED, labelsize=13, length=3.5)
    ax.grid(True, color=GRID, lw=.7, alpha=.85)
    ax.set_axisbelow(True)


def framing(fig, title, subtitle):
    fig.text(.07, .938, title, fontsize=25, color=INK, weight="semibold", va="top")
    return fig.text(.07, .872, subtitle, fontsize=13, color=MUTED, va="top")


def body_patch(ax, shape):
    face, edge = "#e6ebed", "#677984"
    if shape == "circle":
        ax.add_patch(Circle((0, 0), 15, fc=face, ec=edge, lw=1.6, zorder=2))
    else:
        ax.add_patch(FancyBboxPatch((-15, -15), 30, 30,
                                   boxstyle="round,pad=0,rounding_size=5",
                                   fc=face, ec=edge, lw=1.6, zorder=2))


def closure_plot(runs, thresholds):
    fig, axes = figure()
    status = framing(fig, "Closing the fingers around a supported object",
                     "10 MPa fingers  |  Object fixed during closure")
    fig.subplots_adjust(left=.087, right=.977, top=.793, bottom=.203, wspace=.13)
    artists = {}
    for ax, shape in zip(axes, SHAPES):
        color = PANEL_COLOR[shape]
        ax.set_title(TITLE[shape], color=INK, fontsize=18, pad=11)
        style_axes(ax)
        ax.set(xlim=(-37, 37), ylim=(-26, 43), xticks=(-30, -15, 0, 15, 30),
               yticks=(-20, -10, 0, 10, 20, 30, 40), aspect="equal")
        ax.set_xlabel("Horizontal position, x [mm]", fontsize=13, color=INK, labelpad=7)
        body_patch(ax, shape)
        strokes, clamps, nodes = [], [], []
        for _ in (1, -1):
            line, = ax.plot([], [], color=color, lw=3.3, solid_capstyle="round", zorder=4)
            clamp, = ax.plot([], [], marker="s", ms=7, color=INK, ls="none", zorder=5)
            node, = ax.plot([], [], marker="o", ms=7, color=CONTACT, ls="none",
                            markeredgewidth=.75, markeredgecolor="white", zorder=6)
            strokes.append(line)
            clamps.append(clamp)
            nodes.append(node)
        artists[shape] = (strokes, clamps, nodes)
    axes[0].set_ylabel("Vertical position, y [mm]", fontsize=13, color=INK, labelpad=8)
    fig.legend(handles=[
        Line2D([0], [0], color=CIRCLE, lw=3, label="Finger centerline"),
        Line2D([0], [0], color=INK, marker="s", lw=0, label="Clamp"),
        Line2D([0], [0], color=CONTACT, marker="o", lw=0, label="Contact node"),
    ], loc="lower center", bbox_to_anchor=(.5, .045), ncols=3,
       frameon=False, fontsize=14, labelcolor=INK)

    def update(index):
        u = APPROACH_MM[index]
        status.set_text(f"10 MPa fingers  |  u = {u:4.1f} mm per finger  |  Object fixed during closure")
        for shape in SHAPES:
            state = runs[shape][0][index]
            q = 1000 * state["coordinates"]
            hit = np.flatnonzero(state["loads"] > 1e-9) + 1
            lines, clamps, nodes = artists[shape]
            for k, sign in enumerate((1, -1)):
                lines[k].set_data(sign * q[:, 0], q[:, 1])
                clamps[k].set_data([sign * q[0, 0]], [q[0, 1]])
                nodes[k].set_data(sign * q[hit, 0], q[hit, 1])
    return fig, update


def force_plot(runs, thresholds):
    fig, axes = figure()
    status = framing(fig, "Can the grip balance the weight at release?",
                     "10 MPa fingers  |  Friction coefficient μ = 0.4")
    weight = 1000 * WEIGHT
    curves = {}
    for ax, shape in zip(axes, SHAPES):
        color = PANEL_COLOR[shape]
        system = 1000 * runs[shape][1][:, 1:3]
        normal, available = system.T
        low, high = normal - MU * available, normal + MU * available
        curves[shape] = (normal, low, high)
        style_axes(ax)
        ax.set_title(TITLE[shape], color=INK, fontsize=18, pad=12)
        ax.set(xlim=(0, 15), ylim=(-31, 40), xticks=(0, 3, 6, 9, 12, 15),
               yticks=(-30, -20, -10, 0, 10, 20, 30, 40))
        ax.axhline(weight, ls=(0, (5, 3)), color=WEIGHT_COLOR, lw=2.0, zorder=3)
        ax.set_xlabel("Closure per finger, u [mm]", fontsize=13, color=INK, labelpad=9)
    axes[0].set_ylabel("Vertical force, U [mN]", fontsize=14, color=INK, labelpad=10)
    fig.legend(handles=[
        Patch(facecolor="#bfd1d7", edgecolor="#5d8394", label="Available force range"),
        Line2D([0],[0],color=CIRCLE,lw=2,label="Normal contribution"),
        Line2D([0],[0],color=WEIGHT_COLOR,lw=2,ls="--",label=f"Object weight ({weight:.2f} mN)"),
    ], loc="lower center", bbox_to_anchor=(.5, .04), ncols=3,
       frameon=False, fontsize=13, labelcolor=INK)
    previous = []

    def update(index):
        for artist in previous:
            artist.remove()
        previous.clear()
        u = APPROACH_MM[index]
        status.set_text(f"10 MPa fingers  |  μ = 0.4  |  u = {u:4.1f} mm per finger  |  Instant-of-release check")
        sl = slice(None, index + 1)
        for ax, shape in zip(axes, SHAPES):
            color = PANEL_COLOR[shape]
            normal, low, high = curves[shape]
            x = APPROACH_MM[sl]
            previous.extend([
                ax.fill_between(x, low[sl], high[sl], color=color, alpha=.23, linewidth=0, zorder=2),
                *ax.plot(x, normal[sl], color=color, lw=2.1, zorder=4),
                *ax.plot(x, high[sl], color=color, alpha=.65, lw=1.0, zorder=3),
                *ax.plot(x, low[sl], color=color, alpha=.65, lw=1.0, zorder=3),
                ax.axvline(u, color="#5d6973", lw=1, alpha=.72, zorder=4),
                ax.scatter([u], [high[index]], s=24, c=color, zorder=5),
            ])
            threshold = thresholds[shape]
            if u+1e-10 >= threshold:
                previous.extend([
                    ax.scatter([threshold], [weight], s=44, c=WEIGHT_COLOR, zorder=6),
                    ax.annotate(f"First hold: {threshold:.1f} mm", xy=(threshold, weight),
                                xytext=(-8, 27), textcoords="offset points", ha="right",
                                color=INK, fontsize=12, weight="medium",
                                arrowprops={"arrowstyle":"-", "color": MUTED, "lw":.9}, zorder=7),
                ])
    return fig, update


def render(name, maker, runs, thresholds):
    fig, update = maker(runs, thresholds)
    update(len(APPROACH_MM) - 1)
    fig.savefig(HERE / f"{name}_poster.png", dpi=DPI, facecolor="white")
    chosen = set(range(0, len(APPROACH_MM), 2))
    for u in thresholds.values():
        chosen.update(np.flatnonzero(np.isclose(APPROACH_MM, u)).tolist())
    order = [0] * 10 + sorted(chosen) + [len(APPROACH_MM) - 1] * 28
    writer = FFMpegWriter(fps=FPS, codec="libx264", bitrate=2500,
                          extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"])
    with writer.saving(fig, str(HERE / f"{name}.mp4"), dpi=DPI):
        for i in order:
            update(i)
            writer.grab_frame(facecolor="white")
    plt.close(fig)


def make_gif(name):
    path = HERE / f"{name}.mp4"
    out = HERE / f"{name}.gif"
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(path),
         "-filter_complex",
         "[0:v]fps=12,scale=960:-1:flags=lanczos,split[frames][palettein];"
         "[palettein]palettegen=max_colors=96[palette];"
         "[frames][palette]paletteuse=dither=sierra2_4a",
         "-loop", "0", str(out)],
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gif", action="store_true")
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "savefig.facecolor": "white", "mathtext.default":"regular"})
    runs = {shape: sweep(E_MPA, shape) for shape in SHAPES}
    thresholds = {shape: first_hold(values, MU) for shape, (_, values) in runs.items()}
    expected = {"circle": 9.9, "rounded square": 7.7}
    for shape, u in expected.items():
        assert np.isclose(thresholds[shape], u), (shape, thresholds[shape], u)
        for index in (0, len(APPROACH_MM) - 1):
            assert np.isfinite(runs[shape][1][index]).all()
        print(f"{TITLE[shape]}: first tested admissible hold at {thresholds[shape]:.1f} mm",
              flush=True)
    specs = (("closure", closure_plot), ("force_balance", force_plot))
    for name, maker in specs:
        render(name, maker, runs, thresholds)
        if args.gif:
            make_gif(name)
        print(f"Rendered {name}.mp4 and poster", flush=True)


if __name__ == "__main__":
    main()
