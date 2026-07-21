"""Step 9 — what does forgetting actually LOOK like?

The accuracy matrix tells you a task dropped to zero. It does not tell you why.
This script trains on task A, then task B, and prints the model's actual
predictions on task A at every point in between.

What you see is the interesting part: the model does not go blank or random. It
answers task A's questions using task B's label vocabulary — ask it about a movie
review after it has been trained on news topics and it will confidently say
"sports". The knowledge is not necessarily gone; the OUTPUT INTERFACE has been
overwritten.

That distinction is why replay (which keeps showing the old interface) works so
well, and why methods that only constrain weights struggle.

    python 09_what_did_it_forget.py --task-a sentiment --task-b topic
"""

import argparse
from collections import Counter

from cl.data import MAX_NEW_TOKENS, load_task, normalize
from cl.evaluate import generate_answers
from cl.model import load_model, load_tokenizer
from cl.train import train_task
from cl.utils import RunLog, get_device, set_seed


def report(model, tok, task, examples, when, n_show=8):
    preds = generate_answers(model, tok, examples, max_new_tokens=MAX_NEW_TOKENS[task],
                             batch_size=32)
    acc = sum(normalize(p) == normalize(e["answer"]) for p, e in zip(preds, examples)) / len(examples)
    counts = Counter(normalize(p) or "<empty>" for p in preds)

    print(f"\n--- {task} predictions {when} ---")
    print(f"accuracy: {acc*100:.1f}%")
    print("what it says now:")
    for word, n in counts.most_common(6):
        print(f"    {n/len(preds)*100:5.1f}%  {word!r}")
    print("examples:")
    for p, e in list(zip(preds, examples))[:n_show]:
        mark = "ok " if normalize(p) == normalize(e["answer"]) else "XX "
        print(f"    {mark} gold={e['answer']!r:<14} pred={p.strip()!r}")
    return acc, dict(counts.most_common(8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-a", default="sentiment", help="the task that gets forgotten")
    ap.add_argument("--task-b", default="topic", help="the task that overwrites it")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--n-eval", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="09_forget_anatomy")
    args = ap.parse_args()

    set_seed(args.seed)
    tok = load_tokenizer()
    model = load_model(device=get_device())

    a_train, a_eval = load_task(args.task_a, seed=args.seed, n_eval=args.n_eval)
    b_train, _ = load_task(args.task_b, seed=args.seed, n_eval=8)

    log = RunLog(args.name, "diagnostic", [args.task_a, args.task_b], vars(args))

    acc0, dist0 = report(model, tok, args.task_a, a_eval, "BEFORE any training")

    train_task(model, tok, a_train, steps=args.steps, lr=args.lr,
               batch_size=args.batch_size, desc=f"train:{args.task_a}")
    acc1, dist1 = report(model, tok, args.task_a, a_eval, f"after training on {args.task_a}")

    train_task(model, tok, b_train, steps=args.steps, lr=args.lr,
               batch_size=args.batch_size, desc=f"train:{args.task_b}")
    acc2, dist2 = report(model, tok, args.task_a, a_eval, f"after training on {args.task_b}")

    print("\n" + "=" * 70)
    print(f"{args.task_a} accuracy:  {acc0*100:.1f}%  ->  {acc1*100:.1f}%  ->  {acc2*100:.1f}%")
    print(f"and its answers are now drawn from {args.task_b}'s label space:")
    print(f"    {list(dist2)[:6]}")
    print("Knowledge vs interface: the model did not become confused, it became")
    print(f"confidently a {args.task_b} classifier.")
    print("=" * 70)

    log.set("accuracy", {"before": acc0, "after_a": acc1, "after_b": acc2})
    log.set("prediction_distribution",
            {"before": dist0, f"after_{args.task_a}": dist1, f"after_{args.task_b}": dist2})
    log.save()


if __name__ == "__main__":
    main()
