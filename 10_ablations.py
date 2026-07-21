"""Step 10 — forgetting is a dial, not a fact.

Scripts 02-07 each give one number. This one sweeps a single knob and plots how
forgetting responds, which is where the intuition actually comes from:

    --sweep lr        forgetting rises steeply with learning rate. The same model,
                      same data, same order — only the step size changed.
    --sweep steps     the longer you train per task, the more you overwrite.
    --sweep replay-k  how few old examples you can get away with (spoiler: few).
    --sweep lam       EWC's stability/plasticity trade-off, drawn as a curve:
                      learning accuracy falls as forgetting falls.

Each point trains the whole stream from scratch, so this is the expensive script.
Start with --steps 100 and a short sweep.

    python 10_ablations.py --sweep lr --values 1e-5 3e-5 5e-5 1e-4
    python 10_ablations.py --sweep lam --values 0 1e4 1e6 1e8
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cl.data import TASK_ORDER, load_stream
from cl.experiment import run_stream
from cl.model import load_tokenizer
from cl.plotting import GRID, INK, INK_2, SERIES, SURFACE, _spread_labels, _style
from cl.utils import RESULTS_DIR, RunLog

SWEEPS = {
    #  name       -> (kwarg passed to run_stream, method, default values, x-axis label)
    "lr":       ("lr", "naive", [1e-5, 3e-5, 5e-5, 1e-4], "learning rate"),
    "steps":    ("steps", "naive", [50, 100, 200, 400], "training steps per task"),
    "replay-k": ("replay_k", "replay", [0, 1, 2, 4, 8], "old examples per batch"),
    "lam":      ("lam", "ewc", [0, 1e4, 1e6, 1e8], "EWC lambda"),
}


def plot_sweep(values, points, xlabel, title, path, logx=True):
    """Two lines that must be read together: what you keep vs what you can still learn."""
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor(SURFACE)
    _style(ax)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)

    series = [
        ("learning accuracy (plasticity)", [p["learning_accuracy"] * 100 for p in points], SERIES[0]),
        ("average accuracy at the end", [p["avg_accuracy"] * 100 for p in points], SERIES[1]),
        ("forgetting", [p["forgetting"] * 100 for p in points], SERIES[3]),
    ]
    xs = [v if v > 0 else min([v for v in values if v > 0] or [1]) / 10 for v in values] if logx else values
    for label, ys, colour in series:
        ax.plot(xs, ys, color=colour, linewidth=2, marker="o", markersize=7,
                markeredgecolor=SURFACE, markeredgewidth=2, label=label, zorder=3)
    for label, y in _spread_labels([s[0] for s in series], [s[1][-1] for s in series], min_gap=6.0):
        ax.annotate(label, (xs[-1], y), xytext=(8, 0), textcoords="offset points",
                    color=INK_2, fontsize=9, va="center")

    if logx and all(x > 0 for x in xs):
        ax.set_xscale("log")
    ax.set_xticks(xs, [f"{v:g}" for v in values], color=INK_2, fontsize=9)
    ax.set_xlabel(xlabel, color=INK_2, fontsize=10, labelpad=6)
    ax.set_ylabel("accuracy (%)", color=INK_2, fontsize=10)
    ax.set_ylim(-2, 102)
    ax.set_title(title, color=INK, fontsize=13, pad=12, loc="left")
    ax.margins(x=0.18)
    leg = ax.legend(frameon=False, fontsize=9, loc="upper center",
                    bbox_to_anchor=(0.5, -0.16), ncol=3)
    for t in leg.get_texts():
        t.set_color(INK_2)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=160, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", choices=list(SWEEPS), default="lr")
    ap.add_argument("--values", nargs="*", type=float, default=None)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--n-eval", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tasks", nargs="*", default=TASK_ORDER)
    ap.add_argument("--replot", action="store_true",
                    help="rebuild the figure from a previous sweep's JSON, training nothing")
    args = ap.parse_args()

    kwarg, method, default_values, xlabel = SWEEPS[args.sweep]
    values = args.values if args.values is not None else default_values

    if args.replot:
        with open(os.path.join(RESULTS_DIR, f"10_sweep_{args.sweep}.json")) as f:
            saved = json.load(f)["extra"]["sweep"]
        plot_sweep(saved["values"], saved["points"], xlabel, f"Forgetting vs {xlabel}",
                   os.path.join(RESULTS_DIR, f"10_sweep_{args.sweep}.png"),
                   logx=args.sweep in ("lr", "lam"))
        return
    if kwarg == "steps":
        values = [int(v) for v in values]
    if kwarg == "replay_k":
        values = [int(v) for v in values]

    tok = load_tokenizer()
    stream = load_stream(args.tasks, seed=args.seed, n_train=args.n_train, n_eval=args.n_eval)

    base = dict(steps=args.steps, lr=args.lr, batch_size=args.batch_size,
                seed=args.seed, method=method, tokenizer=tok)

    log = RunLog(f"10_sweep_{args.sweep}", f"ablation:{args.sweep}", args.tasks, vars(args))
    points, matrices = [], []
    for v in values:
        print(f"\n===== {args.sweep} = {v:g}  (method={method}) =====")
        kwargs = dict(base)
        kwargs[kwarg] = v
        matrix, zeroshot, summary = run_stream(args.tasks, stream, **kwargs)
        print(f"  -> ACC {summary['avg_accuracy']*100:.1f}  "
              f"LA {summary['learning_accuracy']*100:.1f}  "
              f"FGT {summary['forgetting']*100:.1f}")
        points.append(summary)
        matrices.append(matrix)

    log.set("sweep", {"knob": args.sweep, "values": values,
                      "points": points, "matrices": matrices})
    log.save()

    print("\n| {:<12} | {:>8} | {:>12} | {:>11} |".format(args.sweep, "avg acc", "learning acc", "forgetting"))
    print("|" + "-" * 14 + "|" + "-" * 10 + "|" + "-" * 14 + "|" + "-" * 13 + "|")
    for v, p in zip(values, points):
        print("| {:<12g} | {:>8.1f} | {:>12.1f} | {:>11.1f} |".format(
            v, p["avg_accuracy"] * 100, p["learning_accuracy"] * 100, p["forgetting"] * 100))

    plot_sweep(values, points, xlabel,
               f"Forgetting vs {xlabel}",
               os.path.join(RESULTS_DIR, f"10_sweep_{args.sweep}.png"),
               logx=args.sweep in ("lr", "lam"))


if __name__ == "__main__":
    main()
