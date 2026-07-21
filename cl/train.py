"""The single training loop every experiment shares.

Written by hand on purpose — no Trainer, no TRL. There is exactly one place where
the loss is computed, and every continual-learning method in this repo plugs into
it through two small hooks:

    reg.extra_loss(model, batch, outputs) -> extra term added to the LM loss
    reg.after_task(model, tokenizer, examples) -> consolidate after a stage ends

EWC and LwF are `extra_loss`. Replay is `replay_sampler` (it changes the batch, not
the loss). Per-task LoRA changes neither — it changes which parameters exist.
"""

import math
import random

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import collate, encode_example


class Regularizer:
    """No-op base class. Naive sequential finetuning uses exactly this."""

    name = "none"

    def extra_loss(self, model, batch, outputs):
        """An extra term added to the loss before backward() (LwF)."""
        return None

    def after_backward(self, model):
        """A correction applied straight to .grad after backward() (EWC).

        Returns the penalty value, for logging only.
        """
        return 0.0

    def after_task(self, model, tokenizer, examples):
        """Consolidate whatever this method needs to remember (EWC's Fisher)."""
        pass

    def state(self):
        return {}


def make_loader(tokenizer, examples, batch_size, shuffle=True, max_len=512):
    """A loader that yields the RAW examples in each batch.

    Tokenization happens in the training loop rather than here, so that replayed
    examples can simply be appended to the list before it is encoded — no unpicking
    of already-padded tensors.
    """
    return DataLoader(
        examples,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=list,  # a batch is just a list of {"instruction", "answer"}
        drop_last=False,
    )


def encode_batch(tokenizer, examples, max_len=512):
    return collate([encode_example(tokenizer, ex, max_len=max_len) for ex in examples],
                   tokenizer.pad_token_id)


def train_task(
    model,
    tokenizer,
    examples,
    *,
    steps=300,
    lr=1e-5,
    batch_size=8,
    max_len=512,
    warmup_frac=0.03,
    grad_clip=1.0,
    reg=None,
    replay_sampler=None,
    replay_k=0,
    log_every=25,
    desc="train",
):
    """Train on one task's data for `steps` optimizer steps. Returns mean loss."""
    device = next(model.parameters()).device
    reg = reg or Regularizer()
    model.train()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, betas=(0.9, 0.95))

    warmup = max(1, int(steps * warmup_frac))

    def lr_at(step):  # linear warmup then cosine decay to 10% of peak
        if step < warmup:
            return step / warmup
        prog = (step - warmup) / max(1, steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)

    # Replay keeps the batch the SAME SIZE: k slots of new data are given up to old
    # data. That is what makes the comparison against naive honest — same compute,
    # same memory, same number of tokens per step — and it stops long sequences
    # from blowing up the batch when replayed examples are spliced in.
    n_new = batch_size - replay_k if (replay_sampler is not None and replay_k > 0) else batch_size
    if n_new < 1:
        raise ValueError(f"replay_k={replay_k} leaves no room in a batch of {batch_size}")
    loader = make_loader(tokenizer, examples, n_new, max_len=max_len)
    it = iter(loader)
    losses, extras = [], []
    pbar = tqdm(range(steps), desc=desc, leave=False)

    for step in pbar:
        try:
            batch = next(it)
        except StopIteration:  # more steps than data: just start another epoch
            it = iter(loader)
            batch = next(it)

        # Experience replay: splice old examples into the current batch. The model
        # never stops seeing the old distribution, so it has no reason to drift.
        # `batch` is still a plain list of examples here, so this is a list append.
        if replay_sampler is not None and replay_k > 0:
            batch = batch + replay_sampler(replay_k)

        batch = {k: v.to(device) for k, v in encode_batch(tokenizer, batch, max_len).items()}
        outputs = model(**batch)
        loss = outputs.loss

        extra = reg.extra_loss(model, batch, outputs)
        if extra is not None:
            extras.append(float(extra.detach()))
            loss = loss + extra

        loss.backward()
        penalty = reg.after_backward(model)
        if penalty:
            extras.append(float(penalty))
        torch.nn.utils.clip_grad_norm_(params, grad_clip)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)

        losses.append(float(outputs.loss.detach()))
        if (step + 1) % log_every == 0:
            recent = sum(losses[-log_every:]) / log_every
            msg = {"loss": f"{recent:.3f}"}
            if extras:
                msg["reg"] = f"{sum(extras[-log_every:])/min(len(extras), log_every):.3f}"
            pbar.set_postfix(msg)

    reg.after_task(model, tokenizer, examples)
    return sum(losses) / max(1, len(losses))


class ReservoirBuffer:
    """Fixed-size memory of past examples, filled by reservoir sampling.

    Reservoir sampling keeps a uniform sample of everything ever seen using O(size)
    memory and a single pass — no need to know the stream length in advance.
    """

    def __init__(self, size=500, seed=0):
        self.size = size
        self.items = []
        self.n_seen = 0
        self.rng = random.Random(seed)

    def add_many(self, examples, task=None):
        for ex in examples:
            self.n_seen += 1
            item = dict(ex)
            if task:
                item["task"] = task
            if len(self.items) < self.size:
                self.items.append(item)
            else:
                j = self.rng.randrange(self.n_seen)
                if j < self.size:
                    self.items[j] = item

    def sample(self, k):
        if not self.items:
            return []
        return self.rng.sample(self.items, min(k, len(self.items)))

    def __len__(self):
        return len(self.items)

    def composition(self):
        counts = {}
        for it in self.items:
            counts[it.get("task", "?")] = counts.get(it.get("task", "?"), 0) + 1
        return counts
