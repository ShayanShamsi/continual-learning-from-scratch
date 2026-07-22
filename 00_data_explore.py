"""Step 0 — look at the data before touching a model.

Prints the whole task stream, one formatted example each, and then proves that the
label mask really does hide the prompt from the loss. If this step is wrong, every
number in the rest of the project is meaningless.

    python 00_data_explore.py
"""

import argparse

from cl.data import TASK_ORDER, build_prompt, encode_example, load_stream, normalize
from cl.model import load_tokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=200)
    ap.add_argument("--n-eval", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    tok = load_tokenizer()
    stream = load_stream(TASK_ORDER, seed=args.seed, n_train=args.n_train, n_eval=args.n_eval)

    for task in TASK_ORDER:
        ex = stream[task]["train"][0]
        print("\n" + "=" * 78)
        print(f"TASK: {task}")
        print("=" * 78)
        print(ex["instruction"])
        print(f"--> answer: {ex['answer']!r}   (normalized: {normalize(ex['answer'])!r})")

        enc = encode_example(tok, ex)
        n_total = len(enc["input_ids"])
        n_sup = sum(1 for l in enc["labels"] if l != -100)
        print(f"    tokens: {n_total} total, {n_sup} supervised ({n_total - n_sup} masked)")
        supervised = tok.decode([l for l in enc["labels"] if l != -100])
        print(f"    loss is computed on: {supervised!r}")
        assert enc["labels"][: n_total - n_sup] == [-100] * (n_total - n_sup), "mask misaligned!"

    # Show what the model actually sees, template and all.
    print("\n" + "=" * 78)
    print("RAW PROMPT AS FED TO THE MODEL (chat template applied)")
    print("=" * 78)
    print(build_prompt(tok, stream["sentiment"]["train"][0]["instruction"]))

    # Answer-length budget sanity check: are our max_new_tokens generous enough?
    print("\nanswer token lengths (p95) per task:")
    for task in TASK_ORDER:
        lens = sorted(len(tok(e["answer"])["input_ids"]) for e in stream[task]["train"])
        p95 = lens[int(0.95 * (len(lens) - 1))]
        print(f"  {task:<10} median={lens[len(lens)//2]:<3} p95={p95:<3} max={lens[-1]}")

    print("\nAll masks aligned. Data is ready.")


if __name__ == "__main__":
    main()
