"""Step 3 — the upper bound: train on everything at once.

If we are allowed to shuffle all five tasks together (i.i.d. training, the normal
way), there is no forgetting to speak of — nothing is ever "past". This is the
ceiling every continual method is trying to approach without being allowed to keep
all the data.

To keep the comparison honest we run the same number of TOTAL steps as the naive
run (steps * n_tasks) and we record a matrix of the same shape, evaluating after
each equally-sized chunk of joint training.

    python 03_joint_upper_bound.py --steps 200
"""

import argparse
import random

from cl.data import TASK_ORDER, load_stream
from cl.evaluate import evaluate_all
from cl.metrics import format_matrix, summarize
from cl.model import load_model, load_tokenizer
from cl.plotting import plot_matrix
from cl.train import train_task
from cl.utils import RunLog, get_device, set_seed, timer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200, help="steps per chunk; total = steps * n_tasks")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--n-eval", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tasks", nargs="*", default=TASK_ORDER)
    ap.add_argument("--name", default="03_joint")
    args = ap.parse_args()

    set_seed(args.seed)
    device = get_device()
    tok = load_tokenizer()
    model = load_model(device=device)
    stream = load_stream(args.tasks, seed=args.seed, n_train=args.n_train, n_eval=args.n_eval)

    # The one line that makes this the upper bound: all tasks in a single pool.
    pool = [ex for t in args.tasks for ex in stream[t]["train"]]
    random.Random(args.seed).shuffle(pool)
    print(f"[data] joint pool: {len(pool)} examples across {len(args.tasks)} tasks")

    log = RunLog(args.name, "joint", args.tasks, vars(args))
    print("\n=== zero-shot ===")
    zeroshot = evaluate_all(model, tok, stream, args.tasks, desc="zero-shot")
    log.set("zeroshot", zeroshot)

    for i in range(len(args.tasks)):
        print(f"\n=== joint chunk {i+1}/{len(args.tasks)} ===")
        with timer(f"chunk {i+1}"):
            loss = train_task(
                model, tok, pool,
                steps=args.steps, lr=args.lr, batch_size=args.batch_size,
                desc=f"joint:{i+1}",
            )
        accs = evaluate_all(model, tok, stream, args.tasks, desc=f"eval chunk {i+1}")
        log.add_stage(i, "joint", accs, loss)

    zs = [zeroshot[t] for t in args.tasks]
    print("\n" + format_matrix(log.data["matrix"], args.tasks, zeroshot=zs))
    log.set("summary", summarize(log.data["matrix"], zs))
    log.save()
    plot_matrix(log.data["matrix"], args.tasks,
                "Joint training (upper bound) — accuracy matrix",
                f"results/{args.name}_matrix.png", zeroshot=zs)


if __name__ == "__main__":
    main()
