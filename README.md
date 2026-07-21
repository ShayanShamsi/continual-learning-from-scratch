# Continual Learning From Scratch

Companion code for the YouTube tutorial. We take a small instruction-tuned LLM
(`Qwen/Qwen2.5-0.5B-Instruct`), finetune it on a stream of five tasks one after the
other, watch it catastrophically forget — and then fix it four different ways, each
implemented from scratch in plain PyTorch.

No `Trainer`, no TRL, no continual-learning library. Every method is ~40 lines you
can read on screen.

## The stream

| # | task | dataset | answer |
|---|---|---|---|
| 1 | `sentiment` | SST-2 | `positive` / `negative` |
| 2 | `qa` | SQuAD | a short extractive span |
| 3 | `topic` | AG News | `world` / `sports` / `business` / `technology` |
| 4 | `nli` | RTE | `yes` / `no` |
| 5 | `emotion` | dair-ai/emotion | one of six emotion words |

Two choices here were made the hard way, and both are worth a minute on camera:

- **`qa` sits second, not last.** It is the only free-form task, and running it
  last partially *undoes* the label-space collapse the classification tasks cause —
  which makes the final row look deceptively healthy. Stream order is a real
  experimental variable, not a detail.
- **GSM8K is not on the stream.** A 0.5B model scores ~2% on it before training and
  ~6% after. A task the model cannot learn has nothing to forget. It is still in
  the registry (`--tasks ... math`) precisely so you can show that failure mode.

Every task is cast into the same `instruction -> answer` shape, so there is one
loss (causal LM on the answer tokens only) and one metric (exact match). Anything
that changes between stages is the data — so any accuracy drop is *forgetting*,
not a change of objective.

## The one table that matters

After each stage we evaluate on **all** tasks, filling in the accuracy matrix
`R[i][j]` = accuracy on task *j* after training stage *i*. Everything else is
derived from it (`cl/metrics.py`):

- **ACC** — average accuracy at the end. How good is the final model at everything?
- **LA** — learning accuracy, the diagonal. How well was each task learned *when it was current*?
- **BWT** — backward transfer, `R[T-1][j] - R[j][j]`. Strongly negative = catastrophic forgetting.
- **FGT** — forgetting, measured from each task's best-ever score.
- **FWT** — forward transfer vs. the zero-shot row.

Read the table like this:

| LA | forgetting | diagnosis |
|---|---|---|
| high | high | learns each task, then throws it away — **naive finetuning** |
| low | low | too rigid to learn anything new — **EWC with λ far too large** |
| high | low | the method actually works |

## The scripts, in video order

| script | what it teaches |
|---|---|
| `00_data_explore.py` | the stream, the prompt format, and proof the loss is answer-only |
| `01_single_task.py` | the training loop, on one task, so we know it works |
| `02_naive_sequential.py` | **catastrophic forgetting** — train 1→5, watch task 1 collapse |
| `03_joint_upper_bound.py` | train on everything shuffled together — the ceiling |
| `04_ewc.py` | **EWC**: protect *parameters* that mattered (diagonal Fisher, online variant) |
| `05_replay.py` | **experience replay**: a reservoir buffer of old examples in every batch |
| `06_lwf.py` | **LwF**: protect the *function* by distilling from a frozen copy |
| `07_lora_per_task.py` | **parameter isolation**: one LoRA adapter per task (and why it's cheating) |
| `08_compare.py` | the closing table and figure — reads the JSON logs, trains nothing |
| `09_what_did_it_forget.py` | *how* it forgets: the model answers old questions in the new task's label vocabulary |
| `10_ablations.py` | forgetting as a **curve** — sweep learning rate, steps, replay size, or EWC λ |

Shared core in `cl/`: `data.py` (tasks + masking), `train.py` (the one loop +
reservoir buffer), `methods.py` (EWC, LwF), `evaluate.py`, `metrics.py`,
`plotting.py`, `model.py`.

## The hook every method plugs into

`train_task` in `cl/train.py` is the only training loop in the repo. Methods attach
through two calls:

```python
reg.extra_loss(model, batch, outputs)      # extra loss term, added before backward (LwF)
reg.after_backward(model)                  # correction applied straight to .grad (EWC)
reg.after_task(model, tokenizer, examples) # consolidate when a task ends (EWC's Fisher)
```

EWC uses `after_backward` rather than `extra_loss` for a practical reason worth
explaining on camera: its penalty is quadratic, so its gradient is
`lambda * F * (theta - theta*)` in closed form. Adding that to `.grad` directly
gives identical maths without asking autograd to keep a float32 copy of all 500M
parameters alive — which is the difference between fitting in 24 GB and not.

Replay does not use either — it changes the *batch*, not the loss, which is exactly
what makes it a different family of fix. Per-task LoRA changes neither: it changes
which parameters exist.

## Results

Qwen2.5-0.5B-Instruct, 200 steps per task, lr 5e-5, batch 8, seed 0, single A10.
Everything below is reproduced by `bash run_all.sh` and lives in `results/`.

| method | avg acc | learning acc | backward transfer | forgetting |
|---|---|---|---|---|
| Naive sequential | 17.8 | 73.4 | −69.5 | 69.5 |
| LwF | 32.6 | 76.4 | −54.7 | 54.7 |
| Experience replay (500 buffer, k=4) | 67.4 | 74.4 | −8.8 | 9.4 |
| EWC (λ=1e6) | 70.5 | 73.5 | −3.7 | 3.7 |
| *Joint training (upper bound)* | *71.8* | *68.7* | *+3.9* | *0.2* |
| *Per-task LoRA (oracle task id)* | *80.4* | *80.4* | *+0.0* | *0.0* |

The headline: **naive sequential finetuning learns every task well (LA 73.4) and
ends up able to do only the last one (ACC 17.8).** The accuracy matrix is a clean
diagonal with zeros everywhere else — `results/02_naive_matrix.png`.

Things worth pointing at on camera:

- **Replay wins on effort-per-point.** 500 stored examples and 4 replayed slots per
  batch — no extra loss term, no Fisher matrix, ~20 lines — recovers most of the gap.
- **EWC is very sensitive to λ, and the default everyone quotes is far too small.**
  At λ=5000 it does nothing at all (ACC 20.7, indistinguishable from naive) because
  this model's Fisher entries average ~5e-5. At λ=1e6 it is the best non-oracle
  method here. At λ=1e8 it stops forgetting completely (BWT −0.1) *and* stops
  learning — the final task never gets above 0% (`results/ewc_lam1e8_matrix.png`).
  That single sweep is the clearest demonstration of stability vs plasticity in
  the whole repo.
- **LwF underperforms here**, and the reason is instructive: it distils on the *new*
  task's inputs, which are movie reviews when the old skill was answering questions.
  The probe never visits the part of input space the old task lived in.
- **Per-task LoRA tops the table partly because it is given the answer.** It needs
  the task id at test time to pick an adapter, which is a strictly easier problem
  than every other method solves. Say so out loud.
- **But the honest LoRA number is the real surprise of this repo.** Evaluate that
  same run with *one* adapter and no task labels (`last_adapter_only` in
  `results/07_lora.json`) and it still scores **69.7** — versus 17.8 for naive full
  finetuning. Freezing the backbone and training 8.8M low-rank parameters (1.75% of the model) is, by
  itself, one of the most effective anti-forgetting measures here, before any
  continual-learning method is applied at all. Capacity constraint *is* a
  regulariser.

### Forgetting is a dial, not a fact

`python 10_ablations.py --sweep lr` (150 steps/task) sweeps only the learning rate.
Nothing else changes — same data, same order, same model:

| lr | avg acc | learning acc | forgetting |
|---|---|---|---|
| 1e-5 | 77.0 | 78.1 | 1.5 |
| 3e-5 | 63.0 | 79.3 | 20.5 |
| 5e-5 | 17.1 | 79.2 | 77.6 |
| 1e-4 | 8.0 | 60.7 | 65.9 |

Look at the middle column: **the model learns each new task just as well at every
learning rate** (78, 79, 79) — it is only *retention* that falls off a cliff.
Catastrophic forgetting is not something a model has; it is something an optimiser
does to it. Which is also the uncomfortable answer to "how do I avoid this in
practice?" — the cheapest fix is usually a smaller learning rate, and no paper is
going to tell you that. See `results/10_sweep_lr.png`.

## Running it

```bash
bash setup_remote.sh          # venv + deps on the GPU box (or --local)
bash run_all.sh               # every experiment, then the comparison
python 08_compare.py          # rebuild the table/figure from existing logs
```

Individual runs:

```bash
python 02_naive_sequential.py --steps 200
python 04_ewc.py --lam 1e6
python 05_replay.py --buffer-size 500 --replay-k 4
```

Every script writes `results/<name>.json` (config + full accuracy matrix) plus PNG
figures, so `08_compare.py` never has to retrain anything.

**Hardware.** Built and tested on a single NVIDIA A10 (24 GB). Full finetuning of
the 0.5B model in bf16 peaks around 6 GB; a full 5-stage run is a few minutes of
training plus evaluation. Nothing here needs more than one GPU.

## Knobs worth turning on camera

- `--lam` in `04_ewc.py` — the stability/plasticity dial. Too small: forgetting.
  Too large: the model can't learn task 2 at all.
- `--replay-k` / `--buffer-size` in `05_replay.py` — how few old examples you can
  get away with. The answer is usually "shockingly few".
- `--steps` — more training per stage means more forgetting. Forgetting is not a
  fixed property of a model; it is a property of how hard you push it.
- `--tasks` — reorder the stream. Forgetting is not symmetric.
