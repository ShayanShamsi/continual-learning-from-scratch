"""Step 6 — fix #3: Learning without Forgetting.

EWC protects PARAMETERS. LwF protects the FUNCTION: before each task we freeze a
copy of the model, and while training we add a KL term keeping the new model's
output distribution close to the frozen one — evaluated on the new task's inputs,
because that is the only data we are allowed to have.

No stored examples, no Fisher matrix. Costs one extra forward pass per step and a
second copy of the model in memory.

    python 06_lwf.py --steps 200 --alpha 1.0
"""

import argparse

from cl.data import TASK_ORDER, load_stream
from cl.evaluate import evaluate_all
from cl.methods import LwF
from cl.metrics import format_matrix, summarize
from cl.model import load_model, load_tokenizer
from cl.plotting import plot_curves, plot_matrix
from cl.train import train_task
from cl.utils import RunLog, get_device, gpu_mem, set_seed, timer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch-size", type=int, default=4, help="two models in memory: keep it small")
    ap.add_argument("--alpha", type=float, default=1.0, help="distillation weight")
    ap.add_argument("--temperature", type=float, default=2.0)
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--n-eval", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tasks", nargs="*", default=TASK_ORDER)
    ap.add_argument("--name", default="06_lwf")
    args = ap.parse_args()

    set_seed(args.seed)
    device = get_device()
    tok = load_tokenizer()
    model = load_model(device=device)
    stream = load_stream(args.tasks, seed=args.seed, n_train=args.n_train, n_eval=args.n_eval)

    lwf = LwF(model, alpha=args.alpha, temperature=args.temperature)

    log = RunLog(args.name, "lwf", args.tasks, vars(args))
    log.set("method_state", lwf.state())
    print("\n=== zero-shot ===")
    zeroshot = evaluate_all(model, tok, stream, args.tasks, desc="zero-shot")
    log.set("zeroshot", zeroshot)

    for i, task in enumerate(args.tasks):
        print(f"\n=== stage {i+1}/{len(args.tasks)}: {task}  (LwF alpha={args.alpha}) ===")
        # Freeze the CURRENT model as teacher before we start changing it. From
        # task 2 onward this teacher is the one carrying all the old skills.
        if i > 0:
            lwf.set_teacher(model)
        with timer(f"stage {i+1} ({task})"):
            loss = train_task(
                model, tok, stream[task]["train"],
                steps=args.steps, lr=args.lr, batch_size=args.batch_size,
                reg=lwf,
                desc=f"lwf:{task}",
            )
        accs = evaluate_all(model, tok, stream, args.tasks, desc=f"eval after {task}")
        log.add_stage(i, task, accs, loss)

    zs = [zeroshot[t] for t in args.tasks]
    print("\n" + format_matrix(log.data["matrix"], args.tasks, zeroshot=zs))
    print(f"\n{gpu_mem()}")
    log.set("summary", summarize(log.data["matrix"], zs))
    log.save()
    plot_matrix(log.data["matrix"], args.tasks,
                f"Learning without Forgetting (alpha={args.alpha:g}) — accuracy matrix",
                f"results/{args.name}_matrix.png", zeroshot=zs)
    plot_curves(log.data["matrix"], args.tasks,
                "Learning without Forgetting — distilling the old model into the new one",
                f"results/{args.name}_curves.png", zeroshot=zs)


if __name__ == "__main__":
    main()
