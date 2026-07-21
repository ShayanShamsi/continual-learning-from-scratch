"""One reusable "run the whole stream" function.

Scripts 02-07 spell the loop out on purpose — you want to see it written down.
Ablations do not: 10_ablations.py runs the same stream a dozen times with one knob
moved, so it calls this instead.
"""

from .evaluate import evaluate_all
from .metrics import summarize
from .model import load_model, load_tokenizer
from .train import ReservoirBuffer, train_task
from .utils import set_seed


def run_stream(
    tasks,
    stream,
    *,
    steps=200,
    lr=5e-5,
    batch_size=8,
    seed=0,
    method="naive",
    lam=1e6,
    alpha=1.0,
    buffer_size=500,
    replay_k=4,
    eval_zeroshot=True,
    tokenizer=None,
    verbose=True,
):
    """Train through the stream with one method; return (matrix, zeroshot, summary).

    method: "naive" | "ewc" | "lwf" | "replay"
    """
    import gc

    import torch

    from .methods import EWC, LwF  # imported here to keep the module import-light

    set_seed(seed)
    tok = tokenizer or load_tokenizer()
    model = load_model(device=torch.device("cuda" if torch.cuda.is_available() else "cpu"))

    reg, buffer = None, None
    if method == "ewc":
        reg = EWC(model, lam=lam)
    elif method == "lwf":
        reg = LwF(model, alpha=alpha)
    elif method == "replay":
        buffer = ReservoirBuffer(size=buffer_size, seed=seed)

    zeroshot = None
    if eval_zeroshot:
        zs = evaluate_all(model, tok, stream, tasks, desc="zero-shot")
        zeroshot = [zs[t] for t in tasks]

    matrix = []
    for i, task in enumerate(tasks):
        if method == "lwf" and i > 0:
            reg.set_teacher(model)
        train_task(
            model, tok, stream[task]["train"],
            steps=steps, lr=lr, batch_size=batch_size, reg=reg,
            replay_sampler=(buffer.sample if buffer and len(buffer) else None),
            replay_k=replay_k if buffer else 0,
            desc=f"{method}:{task}",
        )
        if buffer:
            buffer.add_many(stream[task]["train"], task=task)
        accs = evaluate_all(model, tok, stream, tasks, desc=f"eval after {task}")
        matrix.append([accs[t] for t in tasks])
        if verbose:
            print(f"  [{method}] after {task}: avg={sum(matrix[-1])/len(tasks)*100:.1f}")

    # Each ablation point trains a fresh model, so give the memory back.
    del model, reg
    gc.collect()
    torch.cuda.empty_cache()
    return matrix, zeroshot, summarize(matrix, zeroshot)
