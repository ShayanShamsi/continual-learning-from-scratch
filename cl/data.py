"""The task stream.

Every task is cast into the SAME shape:

    {"instruction": <what the model is asked>, "answer": <the target string>}

That uniformity is what makes continual learning easy to study here: one loss, one
eval, one model head. The only thing that changes between stages is the data
distribution — so any drop in accuracy on an old task is forgetting, not a change
of objective.

Tasks (in stream order):
    sentiment  SST-2      -> "positive" / "negative"
    qa         SQuAD      -> a short extractive span
    topic      AG News    -> "world" / "sports" / "business" / "technology"
    nli        RTE        -> "yes" / "no"     (does the premise entail the hypothesis?)
    emotion    dair-ai/emotion -> one of six emotion words
"""

import re

import torch
from datasets import load_dataset

# How many examples we keep per task. Small on purpose: the video needs runs that
# finish in minutes, and forgetting is if anything easier to see with less data.
N_TRAIN = 2000
N_EVAL = 300

# Stream order matters, and not only a little. `qa` sits SECOND on purpose: it is
# the one free-form task, and running it last would partially undo the label-space
# collapse the classification tasks cause, making the final row look deceptively
# healthy. Try `--tasks sentiment topic nli emotion qa` on camera to see it.
TASK_ORDER = ["sentiment", "qa", "topic", "nli", "emotion"]

# Longest answer we ever need to generate for a task. Keeping this tight makes
# evaluation much faster than a fixed global max_new_tokens.
MAX_NEW_TOKENS = {"sentiment": 4, "topic": 4, "nli": 4, "emotion": 4,
                  "qa": 16, "math": 12, "paraphrase": 4}

_AG_LABELS = ["world", "sports", "business", "technology"]


# --------------------------------------------------------------------------------------
# formatters: raw HF row -> {"instruction", "answer"}
# --------------------------------------------------------------------------------------

def _fmt_sentiment(r):
    return {
        "instruction": "Is the sentiment of this movie review positive or negative?\n"
                       f"Review: {r['sentence'].strip()}\n"
                       "Answer with one word: positive or negative.",
        "answer": "positive" if r["label"] == 1 else "negative",
    }


def _fmt_topic(r):
    return {
        "instruction": "What is the topic of this news article?\n"
                       f"Article: {r['text'].strip()[:600]}\n"
                       "Answer with one word: world, sports, business, or technology.",
        "answer": _AG_LABELS[r["label"]],
    }


def _fmt_nli(r):
    # RTE label 0 = entailment, 1 = not entailment.
    return {
        "instruction": "Does the premise imply the hypothesis?\n"
                       f"Premise: {r['sentence1'].strip()}\n"
                       f"Hypothesis: {r['sentence2'].strip()}\n"
                       "Answer with one word: yes or no.",
        "answer": "yes" if r["label"] == 0 else "no",
    }


def _fmt_math(r):
    # GSM8K answers look like "...reasoning...\n#### 42". We keep only the number:
    # no chain of thought, so the task stays short and the metric stays crisp.
    final = r["answer"].split("####")[-1].strip().replace(",", "")
    return {
        "instruction": f"Solve this math problem.\nProblem: {r['question'].strip()}\n"
                       "Answer with only the final number.",
        "answer": final,
    }


_EMOTION_LABELS = ["sadness", "joy", "love", "anger", "fear", "surprise"]


def _fmt_emotion(r):
    return {
        "instruction": "Which emotion does this message express?\n"
                       f"Message: {r['text'].strip()}\n"
                       "Answer with one word: sadness, joy, love, anger, fear, or surprise.",
        "answer": _EMOTION_LABELS[r["label"]],
    }


def _fmt_paraphrase(r):
    return {
        "instruction": "Do these two sentences mean the same thing?\n"
                       f"A: {r['sentence1'].strip()}\n"
                       f"B: {r['sentence2'].strip()}\n"
                       "Answer with one word: same or different.",
        "answer": "same" if r["label"] == 1 else "different",
    }


def _fmt_qa(r):
    ans = r["answers"]["text"][0].strip()
    return {
        "instruction": "Answer the question using the passage.\n"
                       f"Passage: {r['context'].strip()[:900]}\n"
                       f"Question: {r['question'].strip()}\n"
                       "Answer with a short span copied from the passage.",
        "answer": ans,
    }


# --------------------------------------------------------------------------------------
# loaders
# --------------------------------------------------------------------------------------

TASKS = {
    "sentiment": dict(hf=("nyu-mll/glue", "sst2"), train="train", eval="validation", fmt=_fmt_sentiment),
    "topic":     dict(hf=("fancyzhx/ag_news", None), train="train", eval="test", fmt=_fmt_topic),
    "nli":       dict(hf=("nyu-mll/glue", "rte"), train="train", eval="validation", fmt=_fmt_nli),
    "emotion":   dict(hf=("dair-ai/emotion", None), train="train", eval="test", fmt=_fmt_emotion),
    "qa":        dict(hf=("rajpurkar/squad", None), train="train", eval="validation", fmt=_fmt_qa),
    # Available via --tasks but NOT on the default stream:
    #   math       GSM8K without chain of thought is simply out of reach for a 0.5B
    #              model (~5% before and after training). A task the model cannot
    #              learn has nothing to forget, so it teaches nothing here — but it
    #              is worth showing on camera once, as a lesson in picking benchmarks.
    #   paraphrase MRPC, a fine extra task if you want a 6-stage stream.
    "math":       dict(hf=("openai/gsm8k", "main"), train="train", eval="test", fmt=_fmt_math),
    "paraphrase": dict(hf=("nyu-mll/glue", "mrpc"), train="train", eval="validation",
                       fmt=_fmt_paraphrase),
}


def load_task(name: str, seed: int = 0, n_train: int = N_TRAIN, n_eval: int = N_EVAL):
    """Return (train_examples, eval_examples) as lists of {"instruction", "answer"}."""
    spec = TASKS[name]
    path, config = spec["hf"]
    out = {}
    for split_key, n in (("train", n_train), ("eval", n_eval)):
        ds = load_dataset(path, config, split=spec[split_key])
        # Deterministic subsample: same seed -> same data, always.
        ds = ds.shuffle(seed=seed).select(range(min(n, len(ds))))
        out[split_key] = [spec["fmt"](r) for r in ds]
    return out["train"], out["eval"]


def load_stream(names=None, seed: int = 0, n_train: int = N_TRAIN, n_eval: int = N_EVAL):
    """Load every task in the stream once, up front."""
    names = names or TASK_ORDER
    stream = {}
    for name in names:
        tr, ev = load_task(name, seed=seed, n_train=n_train, n_eval=n_eval)
        stream[name] = {"train": tr, "eval": ev}
        print(f"[data] {name:<10} train={len(tr):<5} eval={len(ev)}")
    return stream


# --------------------------------------------------------------------------------------
# tokenization: the crucial bit is that loss is computed on the ANSWER ONLY
# --------------------------------------------------------------------------------------

def build_prompt(tokenizer, instruction: str) -> str:
    """Render the instruction through the model's chat template, ending ready for the answer."""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": instruction}],
        tokenize=False,
        add_generation_prompt=True,
    )


def encode_example(tokenizer, ex, max_len: int = 512):
    """Tokenize one example into input_ids + labels, with the prompt masked out.

    labels = [-100, -100, ..., -100, <answer tokens>, <eos>]

    If we did not mask, the model would also be trained to reproduce the prompt,
    which wastes capacity and muddies every forgetting measurement.
    """
    prompt = build_prompt(tokenizer, ex["instruction"])
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(ex["answer"], add_special_tokens=False)["input_ids"]
    answer_ids = answer_ids + [tokenizer.eos_token_id]

    # Truncate from the LEFT of the prompt so the answer and the instruction's
    # tail (which holds the "answer with..." directive) always survive.
    keep = max_len - len(answer_ids)
    if len(prompt_ids) > keep:
        prompt_ids = prompt_ids[-keep:]

    input_ids = prompt_ids + answer_ids
    labels = [-100] * len(prompt_ids) + answer_ids
    return {"input_ids": input_ids, "labels": labels}


def collate(batch, pad_token_id: int):
    """Right-pad a list of encoded examples into tensors."""
    n = max(len(b["input_ids"]) for b in batch)
    input_ids, labels, attn = [], [], []
    for b in batch:
        pad = n - len(b["input_ids"])
        input_ids.append(b["input_ids"] + [pad_token_id] * pad)
        labels.append(b["labels"] + [-100] * pad)
        attn.append([1] * len(b["input_ids"]) + [0] * pad)
    return {
        "input_ids": torch.tensor(input_ids),
        "labels": torch.tensor(labels),
        "attention_mask": torch.tensor(attn),
    }


# --------------------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------------------

_PUNCT = re.compile(r"[^a-z0-9 ]")


def normalize(s: str) -> str:
    s = s.strip().lower()
    s = s.split("\n")[0]
    s = _PUNCT.sub("", s)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred: str, gold: str) -> float:
    return float(normalize(pred) == normalize(gold))
