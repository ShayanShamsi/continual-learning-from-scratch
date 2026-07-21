"""Step 2 — naive sequential finetuning. THE demo.

Train on task 1, then task 2, then 3, 4, 5 — each time on that task's data only,
exactly the way you would finetune normally. After every stage we evaluate on ALL
five tasks and fill in one row of the accuracy matrix.

Watch the first column. The model learns sentiment, and then unlearns it.
That collapse is catastrophic forgetting, and it is the whole reason this field
exists.

    python 02_naive_sequential.py --steps 200
"""

import argparse

from cl.data import TASK_ORDER, load_stream
from cl.evaluate import evaluate_all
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
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--n-eval", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tasks", nargs="*", default=TASK_ORDER)
    ap.add_argument("--name", default="02_naive")
    args = ap.parse_args()

    set_seed(args.seed)
    device = get_device()
    tok = load_tokenizer()
    model = load_model(device=device)
    stream = load_stream(args.tasks, seed=args.seed, n_train=args.n_train, n_eval=args.n_eval)

    log = RunLog(args.name, "naive", args.tasks, vars(args))

    # Row zero: what the pretrained model can already do. Forward transfer is
    # measured against this, and it tells us the floor for every task.
    print("\n=== zero-shot (before any training) ===")
    zeroshot = evaluate_all(model, tok, stream, args.tasks, desc="zero-shot")
    log.set("zeroshot", zeroshot)

    for i, task in enumerate(args.tasks):
        print(f"\n=== stage {i+1}/{len(args.tasks)}: training on {task} ===")
        with timer(f"stage {i+1} ({task})"):
            loss = train_task(
                model, tok, stream[task]["train"],
                steps=args.steps, lr=args.lr, batch_size=args.batch_size,
                desc=f"train:{task}",
            )
        # Evaluate on EVERY task, not just the one we just trained on.
        accs = evaluate_all(model, tok, stream, args.tasks, desc=f"eval after {task}")
        log.add_stage(i, task, accs, loss)

    zs = [zeroshot[t] for t in args.tasks]
    print("\n" + format_matrix(log.data["matrix"], args.tasks, zeroshot=zs))
    print(f"\n{gpu_mem()}")

    log.set("summary", summarize(log.data["matrix"], zs))
    log.save()
    plot_matrix(log.data["matrix"], args.tasks,
                "Naive sequential finetuning — accuracy matrix",
                f"results/{args.name}_matrix.png", zeroshot=zs)
    plot_curves(log.data["matrix"], args.tasks,
                "Naive sequential finetuning — old tasks collapse as new ones are learned",
                f"results/{args.name}_curves.png", zeroshot=zs)


if __name__ == "__main__":
    main()
