"""Figures for the video.

Two forms, each chosen for its job:

  * accuracy matrix -> heatmap. The job is MAGNITUDE on a grid, so it gets a single
    sequential hue, light -> dark, with the number printed in every cell.
  * accuracy over stages -> line chart. The job is CHANGE OVER TIME per task, so it
    gets a fixed-order categorical palette, a legend AND direct end-of-line labels
    (identity is never carried by colour alone).
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from .metrics import summarize

# --- design tokens -------------------------------------------------------------------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

# Fixed categorical order — slot 1 is always the first task, never cycled.
SERIES = ["#2a78d6", "#008300", "#e87ba4", "#eda100", "#1baf7a", "#eb6834", "#4a3aa7", "#e34948"]

# Single-hue sequential ramp (blue 100 -> 700) for the magnitude heatmap.
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue",
    ["#f4f8fe", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"],
)


def _style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(1)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)


def _spread_labels(labels, values, min_gap=4.0):
    """Push end-of-line labels apart so none of them overlap. Returns (label, y)."""
    order = sorted(range(len(labels)), key=lambda i: values[i])
    ys = [float(values[i]) for i in order]
    for k in range(1, len(ys)):  # sweep up
        ys[k] = max(ys[k], ys[k - 1] + min_gap)
    return [(labels[i], ys[k]) for k, i in enumerate(order)]


def plot_matrix(matrix, tasks, title, path, zeroshot=None):
    """Heatmap of R[i][j] = accuracy on task j after training stage i."""
    R = np.asarray(matrix, dtype=float) * 100
    rows = [f"after {i+1}. {t}" for i, t in enumerate(tasks[: R.shape[0]])]
    if zeroshot is not None:
        R = np.vstack([np.asarray(zeroshot, dtype=float) * 100, R])
        rows = ["zero-shot"] + rows

    fig, ax = plt.subplots(figsize=(1.35 * len(tasks) + 4, 0.62 * len(rows) + 2.4))
    fig.patch.set_facecolor(SURFACE)
    im = ax.imshow(R, cmap=SEQ, vmin=0, vmax=100, aspect="auto")

    for i in range(R.shape[0]):
        for j in range(R.shape[1]):
            # Ink flips to white only where the fill is dark enough to need it.
            ax.text(
                j, i, f"{R[i, j]:.0f}",
                ha="center", va="center", fontsize=11,
                color="#ffffff" if R[i, j] > 62 else INK,
            )

    ax.set_xticks(range(len(tasks)), tasks, fontsize=10, color=INK_2)
    ax.set_yticks(range(len(rows)), rows, fontsize=10, color=INK_2)
    ax.set_xlabel("evaluated on", color=INK_2, fontsize=10, labelpad=8)
    ax.set_title(title, color=INK, fontsize=13, pad=14, loc="left")
    # 2px surface gap between cells.
    ax.set_xticks(np.arange(-0.5, len(tasks), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows), 1), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.tick_params(colors=MUTED, length=0)
    for s in ax.spines.values():
        s.set_visible(False)

    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("accuracy (%)", color=INK_2, fontsize=9)
    cb.ax.tick_params(colors=MUTED, labelsize=8, length=0)
    cb.outline.set_visible(False)

    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    print(f"[plot] {path}")


def plot_curves(matrix, tasks, title, path, zeroshot=None):
    """One line per task: how its accuracy moves as later tasks are trained."""
    R = np.asarray(matrix, dtype=float) * 100
    xs = list(range(1, R.shape[0] + 1))
    xlabels = [f"{i+1}. {t}" for i, t in enumerate(tasks[: R.shape[0]])]
    if zeroshot is not None:
        R = np.vstack([np.asarray(zeroshot, dtype=float) * 100, R])
        xs = [0] + xs
        xlabels = ["zero-shot"] + xlabels

    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor(SURFACE)
    _style(ax)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)

    for j, task in enumerate(tasks):
        c = SERIES[j % len(SERIES)]
        ax.plot(xs, R[:, j], color=c, linewidth=2, marker="o", markersize=6,
                markeredgecolor=SURFACE, markeredgewidth=2, label=task, zorder=3)

    # Direct labels at the line ends — required relief for the contrast WARN, and
    # it means the reader never has to hop to the legend. Tasks that finish at the
    # same accuracy (very common here: several of them land on zero) would print
    # on top of each other, so nudge them apart first.
    for task, y in _spread_labels(tasks, R[-1], min_gap=4.0):
        ax.annotate(task, (xs[-1], y), xytext=(8, 0), textcoords="offset points",
                    color=INK_2, fontsize=9, va="center")

    ax.set_xticks(xs, xlabels, rotation=20, ha="right", color=INK_2, fontsize=9)
    ax.set_ylim(-2, 102)
    ax.set_ylabel("accuracy (%)", color=INK_2, fontsize=10)
    ax.set_xlabel("training stage", color=INK_2, fontsize=10, labelpad=6)
    ax.set_title(title, color=INK, fontsize=13, pad=12, loc="left")
    ax.margins(x=0.12)
    leg = ax.legend(frameon=False, fontsize=9, ncol=len(tasks), loc="upper center",
                    bbox_to_anchor=(0.5, -0.22))
    for t in leg.get_texts():
        t.set_color(INK_2)

    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=160, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] {path}")


def plot_comparison(runs, path, zeroshot=None):
    """Method comparison: final average accuracy, and how negative BWT is."""
    names = [r["name"] for r in runs]
    accs = [summarize(r["matrix"])["avg_accuracy"] * 100 for r in runs]
    bwts = [summarize(r["matrix"])["backward_transfer"] * 100 for r in runs]

    fig, axes = plt.subplots(1, 2, figsize=(14, 0.55 * len(runs) + 3.2))
    fig.patch.set_facecolor(SURFACE)
    fig.subplots_adjust(wspace=0.35)

    for ax, vals, title, signed in (
        (axes[0], accs, "Average accuracy after the full stream (%)", False),
        (axes[1], bwts, "Backward transfer (%) — how much old tasks were hurt", True),
    ):
        _style(ax)
        ax.grid(axis="x", color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        y = np.arange(len(names))
        # Signed measure -> polarity colouring: red only where the value is a loss.
        colors = [SERIES[0] if v >= 0 else "#d03b3b" for v in vals] if signed else SERIES[0]
        ax.barh(y, vals, height=0.6, color=colors, zorder=3)
        ax.set_yticks(y, names, color=INK_2, fontsize=10)
        ax.invert_yaxis()
        span = max(abs(min(vals)), abs(max(vals))) or 1
        for i, v in enumerate(vals):
            # Labels sit outside the bar end normally, but a long bar would push its
            # label into the axis labels — so those get labelled on the inside.
            inside = abs(v) > 0.75 * span
            off = 0.02 * span * (1 if v >= 0 else -1)
            ax.text(v - off if inside else v + off, i, f"{v:.1f}", va="center",
                    ha=("right" if v >= 0 else "left") if inside
                       else ("left" if v >= 0 else "right"),
                    color=SURFACE if inside else INK_2, fontsize=9, zorder=4)
        ax.set_title(title, color=INK, fontsize=12, pad=10, loc="left", wrap=True)
        ax.margins(x=0.12)
        if min(vals) < 0:
            ax.axvline(0, color=AXIS, linewidth=1)

    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    print(f"[plot] {path}")
