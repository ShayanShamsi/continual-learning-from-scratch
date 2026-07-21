"""Step 8 — put every method side by side.

Reads the JSON logs written by 02-07 (no training happens here) and produces the
closing table and figure of the video.

    python 08_compare.py
"""

import argparse
import glob
import json
import os

from cl.metrics import format_matrix, summarize
from cl.plotting import plot_comparison, plot_curves, plot_matrix
from cl.utils import RESULTS_DIR

# Display order and human-readable names, matching the order they appear in the video.
LABELS = {
    "02_naive": "Naive sequential",
    "04_ewc": "EWC",
    "06_lwf": "LwF",
    "05_replay": "Experience replay",
    "07_lora": "Per-task LoRA (oracle)",
    "03_joint": "Joint training (upper bound)",
}
ORDER = ["02_naive", "04_ewc", "06_lwf", "05_replay", "07_lora", "03_joint"]


def load_runs(results_dir):
    runs = []
    for key in ORDER:
        path = os.path.join(results_dir, f"{key}.json")
        if not os.path.exists(path):
            print(f"[skip] {key}.json not found — run that script first")
            continue
        with open(path) as f:
            data = json.load(f)
        data["name"] = LABELS.get(key, key)
        data["key"] = key
        runs.append(data)
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=RESULTS_DIR)
    ap.add_argument("--replot", action="store_true",
                    help="also regenerate each run's own figures from its saved matrix")
    args = ap.parse_args()

    runs = load_runs(args.results_dir)
    if not runs:
        print(f"No run logs in {args.results_dir}. Run 02-07 first.")
        return

    tasks = runs[0]["tasks"]
    rows = []
    for r in runs:
        zs = [r.get("extra", {}).get("zeroshot", {}).get(t, 0.0) for t in tasks]
        s = summarize(r["matrix"], zs)
        rows.append((r["name"], s))
        if args.replot:
            # Figures are cheap to rebuild and easy to leave stale, so this
            # regenerates them all from the stored matrices — no training.
            plot_matrix(r["matrix"], tasks, f"{r['name']} — accuracy matrix",
                        os.path.join(args.results_dir, f"{r['key']}_matrix.png"), zeroshot=zs)
            plot_curves(r["matrix"], tasks, f"{r['name']} — accuracy through the stream",
                        os.path.join(args.results_dir, f"{r['key']}_curves.png"), zeroshot=zs)
        print("\n" + "#" * 78)
        print(f"# {r['name']}")
        print("#" * 78)
        print(format_matrix(r["matrix"], tasks, zeroshot=zs))

    # Markdown table — paste straight into the video description / README.
    print("\n\n## Comparison\n")
    print("| method | avg acc | learning acc | backward transfer | forgetting |")
    print("|---|---|---|---|---|")
    for name, s in rows:
        print(f"| {name} | {s['avg_accuracy']*100:.1f} | {s['learning_accuracy']*100:.1f} "
              f"| {s['backward_transfer']*100:+.1f} | {s['forgetting']*100:.1f} |")

    print("\nRead it like this:")
    print("  learning acc high + avg acc low   -> it learns each task then forgets it (naive)")
    print("  learning acc low  + forgetting low -> it is too rigid to learn (EWC, lambda too big)")
    print("  both high                          -> the method actually works")

    plot_comparison(runs, os.path.join(args.results_dir, "comparison.png"))

    stale = set(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(args.results_dir, "*.json")))
    missing = [k for k in ORDER if k not in stale]
    if missing:
        print(f"\n(not yet run: {', '.join(missing)})")


if __name__ == "__main__":
    main()
