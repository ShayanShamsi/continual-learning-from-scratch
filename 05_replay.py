"""Step 5 — fix #2: experience replay.

The simplest idea in continual learning and, annoyingly for the fancier methods,
usually the best one: keep a small buffer of old examples and mix them into every
batch. The model never stops seeing the old distribution, so it never has a reason
to drift away from it.

The buffer is filled by RESERVOIR SAMPLING, so it stays a uniform sample of
everything seen so far, at fixed memory, without knowing the stream length.

    python 05_replay.py --steps 200 --buffer-size 500 --replay-k 4
"""

import argparse

from cl.data import TASK_ORDER, load_stream
from cl.evaluate import evaluate_all
from cl.metrics import format_matrix, summarize
from cl.model import load_model, load_tokenizer
from cl.plotting import plot_curves, plot_matrix
from cl.train import ReservoirBuffer, train_task
from cl.utils import RunLog, get_device, gpu_mem, set_seed, timer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--buffer-size", type=int, default=500, help="examples kept in memory, total")
    ap.add_argument("--replay-k", type=int, default=4, help="old examples spliced into each batch")
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--n-eval", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tasks", nargs="*", default=TASK_ORDER)
    ap.add_argument("--name", default="05_replay")
    args = ap.parse_args()

    set_seed(args.seed)
    device = get_device()
    tok = load_tokenizer()
    model = load_model(device=device)
    stream = load_stream(args.tasks, seed=args.seed, n_train=args.n_train, n_eval=args.n_eval)

    buffer = ReservoirBuffer(size=args.buffer_size, seed=args.seed)

    log = RunLog(args.name, "replay", args.tasks, vars(args))
    log.set("method_state", {"buffer_size": args.buffer_size, "replay_k": args.replay_k})
    print("\n=== zero-shot ===")
    zeroshot = evaluate_all(model, tok, stream, args.tasks, desc="zero-shot")
    log.set("zeroshot", zeroshot)

    for i, task in enumerate(args.tasks):
        n_old = len(buffer)
        print(f"\n=== stage {i+1}/{len(args.tasks)}: {task}  (buffer holds {n_old}) ===")
        with timer(f"stage {i+1} ({task})"):
            loss = train_task(
                model, tok, stream[task]["train"],
                steps=args.steps, lr=args.lr, batch_size=args.batch_size,
                # Replay is not a loss term — it is extra data in the batch.
                replay_sampler=(buffer.sample if n_old else None),
                replay_k=args.replay_k,
                desc=f"replay:{task}",
            )
        # Only AFTER training on it does this task's data enter the memory.
        buffer.add_many(stream[task]["train"], task=task)
        print(f"[buffer] {len(buffer)} stored: {buffer.composition()}")

        accs = evaluate_all(model, tok, stream, args.tasks, desc=f"eval after {task}")
        log.add_stage(i, task, accs, loss)

    log.set("buffer_composition", buffer.composition())
    zs = [zeroshot[t] for t in args.tasks]
    print("\n" + format_matrix(log.data["matrix"], args.tasks, zeroshot=zs))
    print(f"\n{gpu_mem()}")
    log.set("summary", summarize(log.data["matrix"], zs))
    log.save()
    plot_matrix(log.data["matrix"], args.tasks,
                f"Experience replay (buffer={args.buffer_size}) — accuracy matrix",
                f"results/{args.name}_matrix.png", zeroshot=zs)
    plot_curves(log.data["matrix"], args.tasks,
                f"Experience replay — {args.replay_k} old examples per batch is most of the fix",
                f"results/{args.name}_curves.png", zeroshot=zs)


if __name__ == "__main__":
    main()
