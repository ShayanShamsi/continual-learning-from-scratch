"""The continual-learning methods themselves, implemented from scratch.

Each one is a `Regularizer` — it sees every batch and can add a term to the loss,
and it gets a chance to consolidate whatever it needs when a task finishes.

    EWC  — protect weights that MATTERED to old tasks (a quadratic anchor).
    LwF  — protect the model's old FUNCTION (distil from a frozen copy).

Replay lives in cl/train.py (ReservoirBuffer) because it changes the data, not the
loss — a genuinely different family of fix.
"""

import copy

import torch
import torch.nn.functional as F
from tqdm import tqdm

from .data import collate, encode_example
from .train import Regularizer


# ======================================================================================
# Elastic Weight Consolidation
# ======================================================================================

class EWC(Regularizer):
    """Penalise moving parameters that were important to tasks we already learned.

        L = L_task + (lambda/2) * sum_i  F_i * (theta_i - theta*_i)^2

    F is the diagonal of the Fisher information matrix: the expected squared
    gradient of the log-likelihood. A big F_i means "the old task's loss is very
    sensitive to this weight" — so moving it is expensive. A tiny F_i means the
    weight is free real estate for the new task.

    We use the ONLINE variant: instead of storing one (F, theta*) pair per task,
    we keep a single running Fisher, decayed by `gamma` each task. Memory stays
    constant no matter how long the stream gets.
    """

    name = "ewc"

    def __init__(self, model, lam=1e6, gamma=1.0, fisher_batches=32, fisher_bs=4):
        self.lam = lam
        self.gamma = gamma
        self.fisher_batches = fisher_batches
        self.fisher_bs = fisher_bs
        self.fisher = None       # dict name -> fp32 tensor
        self.theta_star = None   # dict name -> fp32 tensor
        self._names = [n for n, p in model.named_parameters() if p.requires_grad]

    # ---- the penalty, applied on every step ----
    #
    # The penalty is quadratic, so its gradient is known in closed form:
    #
    #     d/dtheta  (lambda/2) * F * (theta - theta*)^2  =  lambda * F * (theta - theta*)
    #
    # We add that straight onto .grad after backward() instead of building the
    # penalty as a tensor in the graph. Same maths, but autograd never has to keep
    # a float32 copy of every parameter alive — which for a 0.5B model is the
    # difference between fitting on the GPU and not.
    @torch.no_grad()
    def after_backward(self, model):
        if self.fisher is None:
            return 0.0  # nothing consolidated yet: task 1 trains completely freely
        penalty = 0.0
        for n, p in model.named_parameters():
            if not p.requires_grad or p.grad is None or n not in self.fisher:
                continue
            d = p.detach().float() - self.theta_star[n]
            g = self.fisher[n] * d
            p.grad.add_(g.to(p.grad.dtype), alpha=self.lam)
            penalty += float((g * d).sum()) * self.lam / 2.0
        return penalty

    # ---- consolidation, once per finished task ----
    @torch.no_grad()
    def _snapshot(self, model):
        self.theta_star = {
            n: p.detach().float().clone()
            for n, p in model.named_parameters() if p.requires_grad
        }

    def after_task(self, model, tokenizer, examples):
        print(f"[ewc] estimating diagonal Fisher over {self.fisher_batches} batches...")
        model.eval()
        new_fisher = {
            n: torch.zeros_like(p, dtype=torch.float32)
            for n, p in model.named_parameters() if p.requires_grad
        }

        device = next(model.parameters()).device
        n_used = 0
        for i in tqdm(range(self.fisher_batches), desc="fisher", leave=False):
            chunk = examples[i * self.fisher_bs : (i + 1) * self.fisher_bs]
            if not chunk:
                break
            enc = [encode_example(tokenizer, ex) for ex in chunk]
            batch = {k: v.to(device) for k, v in collate(enc, tokenizer.pad_token_id).items()}

            model.zero_grad(set_to_none=True)
            loss = model(**batch).loss  # = mean NLL of the answer tokens
            loss.backward()
            for n, p in model.named_parameters():
                if p.requires_grad and p.grad is not None:
                    # Squared gradient of the log-likelihood == Fisher diagonal
                    # (empirical Fisher: we use the true labels rather than samples).
                    new_fisher[n] += p.grad.detach().float() ** 2
            n_used += 1

        model.zero_grad(set_to_none=True)
        for n in new_fisher:
            new_fisher[n] /= max(1, n_used)

        if self.fisher is None:
            self.fisher = new_fisher
        else:
            # Online EWC: decay what we knew, add what we just measured.
            for n in new_fisher:
                self.fisher[n] = self.gamma * self.fisher[n] + new_fisher[n]

        self._snapshot(model)
        mean_f = torch.stack([f.mean() for f in self.fisher.values()]).mean()
        print(f"[ewc] fisher consolidated (mean {mean_f:.3e}), anchor updated")
        model.train()

    def state(self):
        return {"lambda": self.lam, "gamma": self.gamma, "fisher_batches": self.fisher_batches}


# ======================================================================================
# Learning without Forgetting
# ======================================================================================

class LwF(Regularizer):
    """Keep the model's OUTPUT DISTRIBUTION close to what it was before this task.

        L = L_task + alpha * T^2 * KL( p_old(.|x)/T || p_new(.|x)/T )

    No old data is stored. We freeze a copy of the model as it was at the start of
    the task and distil from it on the NEW task's inputs — the new data acts as a
    probe of the old function. Temperature T softens both distributions so the
    penalty carries information about the whole ranking, not just the argmax.
    """

    name = "lwf"

    def __init__(self, model, alpha=1.0, temperature=2.0):
        self.alpha = alpha
        self.T = temperature
        self.teacher = None

    def set_teacher(self, model):
        """Snapshot the current model as the frozen teacher for the coming task."""
        self.teacher = copy.deepcopy(model).eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.teacher.config.use_cache = False
        print("[lwf] teacher snapshot taken (frozen copy of the pre-task model)")

    def extra_loss(self, model, batch, outputs):
        if self.teacher is None:
            return None  # first task: there is no old function to preserve yet
        with torch.no_grad():
            t_logits = self.teacher(
                input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
            ).logits

        s_logits = outputs.logits
        # Distil only where a real token sits — padding carries no information.
        mask = batch["attention_mask"].bool()
        s = s_logits[mask].float() / self.T
        t = t_logits[mask].float() / self.T
        kl = F.kl_div(F.log_softmax(s, -1), F.log_softmax(t, -1),
                      reduction="batchmean", log_target=True)
        return self.alpha * (self.T ** 2) * kl

    def state(self):
        return {"alpha": self.alpha, "temperature": self.T}
