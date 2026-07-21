"""Step 1 — train on ONE task, to prove the loop works.

No continual learning yet. We just want to see that the loss falls and that
accuracy on the task jumps well above zero-shot. Everything after this reuses this
exact training loop unchanged.

    python 01_single_task.py --task sentiment --steps 200
"""

import argparse

from cl.data import load_task
from cl.evaluate import evaluate_task
from cl.model import load_model, load_tokenizer
from cl.train import train_task
from cl.utils import RunLog, get_device, gpu_mem, set_seed, timer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="sentiment")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--n-eval", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    set_seed(args.seed)
    device = get_device()
    tok = load_tokenizer()
    model = load_model(device=device)

    train, ev = load_task(args.task, seed=args.seed, n_train=args.n_train, n_eval=args.n_eval)
    print(f"[data] {args.task}: {len(train)} train / {len(ev)} eval")

    print("\n--- before training (zero-shot) ---")
    before = evaluate_task(model, tok, args.task, ev, show=5)
    print(f"zero-shot accuracy: {before*100:.1f}%")

    with timer("train"):
        loss = train_task(
            model, tok, train,
            steps=args.steps, lr=args.lr, batch_size=args.batch_size,
            desc=f"train:{args.task}",
        )

    print("\n--- after training ---")
    after = evaluate_task(model, tok, args.task, ev, show=5)
    print(f"final loss {loss:.3f} | accuracy {before*100:.1f}% -> {after*100:.1f}%  ({gpu_mem()})")

    log = RunLog(args.name or f"01_single_{args.task}", "single_task", [args.task], vars(args))
    log.set("zeroshot", {args.task: before})
    log.add_stage(0, args.task, {args.task: after}, loss)
    log.save()


if __name__ == "__main__":
    main()
