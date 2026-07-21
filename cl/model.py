"""Model + tokenizer loading. One small instruct model, bf16, optionally with LoRA."""

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

transformers.logging.set_verbosity_error()

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"


def load_tokenizer(model_name: str = MODEL_NAME):
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    # Generation is batched, so prompts must be LEFT padded: with right padding the
    # pad tokens would sit between the prompt and the tokens we sample.
    tok.padding_side = "left"
    return tok


def load_model(model_name: str = MODEL_NAME, device=None):
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False  # saves memory during training; re-enabled for eval
    # We only ever decode greedily. Clearing the sampling defaults that ship with
    # the checkpoint keeps transformers from warning about them on every call.
    for k in ("temperature", "top_p", "top_k"):
        setattr(model.generation_config, k, None)
    model.generation_config.do_sample = False
    if device is not None:
        model.to(device)
    return model


def attach_lora(model, r: int = 16, alpha: int = 32, dropout: float = 0.05, name: str = "default"):
    """Wrap the model in a LoRA adapter (used by 07_lora_per_task.py)."""
    from peft import LoraConfig, get_peft_model

    cfg = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, cfg, adapter_name=name)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"[lora] trainable {trainable/1e6:.1f}M / {total/1e6:.1f}M ({100*trainable/total:.2f}%)")
    return model


def n_params(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
