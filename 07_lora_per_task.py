"""Step 7 — fix #4: parameter isolation with one LoRA adapter per task.

If each task gets its own small set of weights and the backbone never moves, then
by construction nothing can be forgotten. Accuracy stays flat forever.

The catch — and it is a big one, say it out loud in the video — is that at test
time you must know WHICH task an input belongs to, in order to pick the adapter.
That is a strictly easier problem than the one the other methods solve. It is also
why we report BOTH numbers here:

    per-task adapter   : the oracle setting (task identity given)
    last adapter only  : what you get if you must answer without knowing the task

    python 07_lora_per_task.py --steps 200
"""

import argparse
import os

from cl.data import TASK_ORDER, load_stream
from cl.evaluate import evaluate_all, evaluate_task
from cl.metrics import format_matrix, summarize
from cl.model import attach_lora, load_model, load_tokenizer
from cl.plotting import plot_matrix
from cl.train import train_task
from cl.utils import RunLog, get_device, gpu_mem, set_seed, timer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-4, help="LoRA likes a bigger LR than full FT")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--n-eval", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tasks", nargs="*", default=TASK_ORDER)
    ap.add_argument("--adapter-dir", default="results/adapters")
    ap.add_argument("--name", default="07_lora")
    args = ap.parse_args()

    set_seed(args.seed)
    device = get_device()
    tok = load_tokenizer()
    base = load_model(device=device)
    stream = load_stream(args.tasks, seed=args.seed, n_train=args.n_train, n_eval=args.n_eval)

    log = RunLog(args.name, "lora_per_task", args.tasks, vars(args))
    print("\n=== zero-shot (frozen backbone, no adapters) ===")
    zeroshot = evaluate_all(base, tok, stream, args.tasks, desc="zero-shot")
    log.set("zeroshot", zeroshot)

    # One PEFT model holding N adapters; the backbone weights are shared and frozen.
    model = attach_lora(base, r=args.rank, name=args.tasks[0])
    for task in args.tasks[1:]:
        from peft import LoraConfig

        model.add_adapter(task, LoraConfig(
            r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
        ))

    for i, task in enumerate(args.tasks):
        print(f"\n=== stage {i+1}/{len(args.tasks)}: {task}  (adapter '{task}') ===")
        model.set_adapter(task)  # only this adapter's params have requires_grad
        with timer(f"stage {i+1} ({task})"):
            loss = train_task(
                model, tok, stream[task]["train"],
                steps=args.steps, lr=args.lr, batch_size=args.batch_size,
                desc=f"lora:{task}",
            )
        os.makedirs(args.adapter_dir, exist_ok=True)
        model.save_pretrained(args.adapter_dir, selected_adapters=[task])

        # Row of the matrix in the ORACLE setting: evaluate each task with its own
        # adapter if it has been trained, otherwise with the current one.
        accs = {}
        for j, t in enumerate(args.tasks):
            model.set_adapter(t if j <= i else task)
            accs[t] = evaluate_task(model, tok, t, stream[t]["eval"])
        print("  " + "  ".join(f"{t}={accs[t]*100:.1f}" for t in args.tasks))
        model.set_adapter(task)
        log.add_stage(i, task, accs, loss)

    # The honest number: one adapter, no task labels at test time.
    print("\n=== single-adapter evaluation (no task identity given) ===")
    model.set_adapter(args.tasks[-1])
    last_only = evaluate_all(model, tok, stream, args.tasks, desc="last adapter")
    log.set("last_adapter_only", last_only)

    zs = [zeroshot[t] for t in args.tasks]
    print("\nORACLE (task identity known — nothing can be forgotten by construction):")
    print(format_matrix(log.data["matrix"], args.tasks, zeroshot=zs))
    print(f"\nlast-adapter-only average: "
          f"{sum(last_only.values())/len(last_only)*100:.1f}%   ({gpu_mem()})")

    log.set("summary", summarize(log.data["matrix"], zs))
    log.save()
    plot_matrix(log.data["matrix"], args.tasks,
                "Per-task LoRA (oracle task identity) — accuracy matrix",
                f"results/{args.name}_matrix.png", zeroshot=zs)


if __name__ == "__main__":
    main()
