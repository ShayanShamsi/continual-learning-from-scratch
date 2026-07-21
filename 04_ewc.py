"""Step 4 — fix #1: Elastic Weight Consolidation.

Same stream, same loop as 02. The only change is one extra object passed into
train_task: an EWC regulariser that adds a quadratic penalty pulling important
weights back toward their old values.

Turn lambda up and forgetting drops — but so does the ability to learn the new
task. That trade-off (stability vs plasticity) is the point of this section.

    python 04_ewc.py --steps 200 --lam 1e6
"""

import argparse

from cl.data import TASK_ORDER, load_stream
from cl.evaluate import evaluate_all
from cl.methods import EWC
from cl.metrics import format_matrix, summarize
from cl.model import load_model, load_tokenizer
from cl.plotting import plot_curves, plot_matrix
from cl.train import train_task
from cl.utils import RunLog, get_device, gpu_mem, set_seed, timer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lam", type=float, default=1e6, help="EWC penalty strength")
    ap.add_argument("--gamma", type=float, default=1.0, help="online Fisher decay")
    ap.add_argument("--fisher-batches", type=int, default=32)
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--n-eval", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tasks", nargs="*", default=TASK_ORDER)
    ap.add_argument("--name", default="04_ewc")
    args = ap.parse_args()

    set_seed(args.seed)
    device = get_device()
    tok = load_tokenizer()
    model = load_model(device=device)
    stream = load_stream(args.tasks, seed=args.seed, n_train=args.n_train, n_eval=args.n_eval)

    ewc = EWC(model, lam=args.lam, gamma=args.gamma, fisher_batches=args.fisher_batches)

    log = RunLog(args.name, "ewc", args.tasks, vars(args))
    log.set("method_state", ewc.state())
    print("\n=== zero-shot ===")
    zeroshot = evaluate_all(model, tok, stream, args.tasks, desc="zero-shot")
    log.set("zeroshot", zeroshot)

    for i, task in enumerate(args.tasks):
        print(f"\n=== stage {i+1}/{len(args.tasks)}: {task}  (EWC lambda={args.lam}) ===")
        with timer(f"stage {i+1} ({task})"):
            loss = train_task(
                model, tok, stream[task]["train"],
                steps=args.steps, lr=args.lr, batch_size=args.batch_size,
                reg=ewc,  # <-- the entire difference from 02_naive_sequential.py
                desc=f"ewc:{task}",
            )
        accs = evaluate_all(model, tok, stream, args.tasks, desc=f"eval after {task}")
        log.add_stage(i, task, accs, loss)

    zs = [zeroshot[t] for t in args.tasks]
    print("\n" + format_matrix(log.data["matrix"], args.tasks, zeroshot=zs))
    print(f"\n{gpu_mem()}")
    log.set("summary", summarize(log.data["matrix"], zs))
    log.save()
    plot_matrix(log.data["matrix"], args.tasks,
                f"EWC (lambda={args.lam:g}) — accuracy matrix",
                f"results/{args.name}_matrix.png", zeroshot=zs)
    plot_curves(log.data["matrix"], args.tasks,
                f"EWC (lambda={args.lam:g}) — weights that mattered are held in place",
                f"results/{args.name}_curves.png", zeroshot=zs)


if __name__ == "__main__":
    main()
