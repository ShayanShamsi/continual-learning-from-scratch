"""Evaluation: greedy-generate an answer, compare with exact match.

Everything here runs under no_grad and is deliberately simple — the same evaluator
is used for every method so the comparison in 08_compare.py is apples to apples.
"""

import torch
from tqdm import tqdm

from .data import MAX_NEW_TOKENS, build_prompt, exact_match


@torch.no_grad()
def generate_answers(model, tokenizer, examples, max_new_tokens=16, batch_size=32, device=None):
    device = device or next(model.parameters()).device
    was_training = model.training
    model.eval()
    prev_cache = model.config.use_cache
    model.config.use_cache = True

    preds = []
    for i in range(0, len(examples), batch_size):
        chunk = examples[i : i + batch_size]
        prompts = [build_prompt(tokenizer, ex["instruction"]) for ex in chunk]
        enc = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
            add_special_tokens=False,
        ).to(device)

        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,               # greedy: the metric must be deterministic
            pad_token_id=tokenizer.pad_token_id,
        )
        # Strip the prompt: only the newly generated tail is the prediction.
        gen = out[:, enc["input_ids"].shape[1] :]
        preds.extend(tokenizer.batch_decode(gen, skip_special_tokens=True))

    model.config.use_cache = prev_cache
    if was_training:
        model.train()
    return preds


def evaluate_task(model, tokenizer, task_name, examples, batch_size=32, show=0):
    """Accuracy (exact match) on one task."""
    preds = generate_answers(
        model,
        tokenizer,
        examples,
        max_new_tokens=MAX_NEW_TOKENS.get(task_name, 16),
        batch_size=batch_size,
    )
    scores = [exact_match(p, ex["answer"]) for p, ex in zip(preds, examples)]
    for p, ex in list(zip(preds, examples))[:show]:
        print(f"    gold={ex['answer']!r:<20} pred={p.strip()!r}")
    return sum(scores) / max(1, len(scores))


def evaluate_all(model, tokenizer, stream, tasks=None, batch_size=32, desc="eval"):
    """Accuracy on EVERY task — this is one row of the accuracy matrix."""
    tasks = tasks or list(stream.keys())
    accs = {}
    for t in tqdm(tasks, desc=desc, leave=False):
        accs[t] = evaluate_task(model, tokenizer, t, stream[t]["eval"], batch_size=batch_size)
    print("  " + "  ".join(f"{t}={accs[t]*100:.1f}" for t in tasks))
    return accs
