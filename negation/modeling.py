from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from negation.common import TRANSLATE_PROMPT, TRANSLATE_PROMPTS


def _apply_chat_template(tokenizer, messages, **kwargs):
    """Apply chat template, disabling thinking mode for models that support it (e.g., Qwen3)."""
    kwargs.setdefault("tokenize", True)
    try:
        out = tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        out = tokenizer.apply_chat_template(messages, **kwargs)
    # Some tokenizers (esp. multimodal/processor-wrapped) return a BatchEncoding
    # or a nested list [[ids]] rather than a flat list[int]. Normalize to list[int].
    if hasattr(out, "input_ids"):
        out = out.input_ids
    if hasattr(out, "tolist"):
        out = out.tolist()
    if isinstance(out, list) and out and isinstance(out[0], list):
        out = out[0]
    return out


def _strip_think_blocks(text: str) -> str:
    """Remove <think>...</think> blocks from generated text."""
    return re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL).strip()


# Hook helpers (used by intervention scripts)

def _get_hidden_states(out):
    """Extract hidden states from a layer's forward output (handles tuple or tensor)."""
    return out[0] if isinstance(out, tuple) else out


def _replace_hidden_states(out, new_hidden):
    """Return modified output with hidden states replaced."""
    if isinstance(out, tuple):
        return (new_hidden,) + out[1:]
    return new_hidden


# Model loading

def get_decoder_layers(model):
    """Return the ModuleList of decoder layers, handling different architectures.

    - Llama/Qwen/Gemma-1B: model.model.layers
    - Gemma 4B (Gemma3ForConditionalGeneration): model.model.language_model.layers
    """
    if hasattr(model, "model"):
        inner = model.model
        # Gemma3ForConditionalGeneration wraps text model in language_model
        if hasattr(inner, "language_model") and hasattr(inner.language_model, "layers"):
            return inner.language_model.layers
        if hasattr(inner, "layers"):
            return inner.layers
    raise AttributeError(f"Cannot find decoder layers for {type(model).__name__}")


@dataclass
class ModelBundle:
    model: AutoModelForCausalLM
    tokenizer: AutoTokenizer
    device: str


def load_model(model_name_or_path: str, device: str = "cuda:0", torch_dtype: str = "auto") -> ModelBundle:
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    if tokenizer.chat_template is None:
        instruct_name = model_name_or_path + "-Instruct"
        print(f"  [load_model] {model_name_or_path} tokenizer has no chat_template; "
              f"borrowing from {instruct_name}")
        instr_tok = AutoTokenizer.from_pretrained(instruct_name)
        tokenizer.chat_template = instr_tok.chat_template
    dtype = torch_dtype
    kwargs = dict(
        device_map=device,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path, use_cache=True, **kwargs)
    except TypeError:
        # Gemma3ForConditionalGeneration doesn't accept use_cache
        model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path, **kwargs)
    model.eval()
    return ModelBundle(model=model, tokenizer=tokenizer, device=device)


# Prompt construction

def make_prompt(sentence: str, lang: str = "vi") -> str:
    template = TRANSLATE_PROMPTS.get(lang, TRANSLATE_PROMPT)
    return template.format(sentence=sentence)


def make_chat_ids(tokenizer, sentence: str, target_prefix: str = "", lang: str = "vi") -> list[int]:
    """Build chat-template-formatted token IDs for a translation prompt.

    If target_prefix is provided, it is appended after the model turn marker
    so that next-token logits are measured at the negation position.
    """
    user_message = make_prompt(sentence, lang=lang)
    messages = [{"role": "user", "content": user_message}]
    ids = list(_apply_chat_template(tokenizer, messages, add_generation_prompt=True))
    if target_prefix:
        prefix_ids = tokenizer.encode(target_prefix, add_special_tokens=False)
        ids = ids + prefix_ids
    return ids


# Generation & logits

def generate_translation(bundle: ModelBundle, sentence: str, max_new_tokens: int = 64, lang: str = "vi") -> str:
    user_message = make_prompt(sentence, lang=lang)
    messages = [{"role": "user", "content": user_message}]
    ids = _apply_chat_template(bundle.tokenizer, messages, add_generation_prompt=True)
    input_ids = torch.tensor([ids], device=bundle.device)
    with torch.no_grad():
        out = bundle.model.generate(
            input_ids,
            do_sample=False,
            max_new_tokens=max_new_tokens,
        )
    generated_ids = out[0][len(ids):]
    text = bundle.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    return _strip_think_blocks(text)


def get_logits_for_next_token(bundle: ModelBundle, prompt: str = None, *, input_ids: list[int] | None = None) -> torch.Tensor:
    if input_ids is not None:
        ids_tensor = torch.tensor([input_ids], device=bundle.device)
    else:
        ids_tensor = bundle.tokenizer(prompt, return_tensors="pt").input_ids.to(bundle.device)
    with torch.no_grad():
        outputs = bundle.model(input_ids=ids_tensor)
    return outputs.logits[:, -1, :]


def tokenize_debug(bundle: ModelBundle, text: str) -> dict[str, Any]:
    ids = bundle.tokenizer.encode(text, add_special_tokens=False)
    tokens = [bundle.tokenizer.decode([tok]) for tok in ids]
    return {"text": text, "token_ids": ids, "token_strs": tokens}


def sequence_logprob(bundle: ModelBundle, prompt: str = None, continuation: str = "", *, prompt_ids: list[int] | None = None) -> float:
    if prompt_ids is None:
        prompt_ids = bundle.tokenizer.encode(prompt, add_special_tokens=False)
    cont_ids = bundle.tokenizer.encode(continuation, add_special_tokens=False)
    full_ids = prompt_ids + cont_ids

    input_ids = torch.tensor([full_ids], device=bundle.device)
    with torch.no_grad():
        logits = bundle.model(input_ids=input_ids).logits

    logprobs = torch.log_softmax(logits, dim=-1)
    # token at position t predicts id at t+1
    total_lp = 0.0
    start = len(prompt_ids)
    for idx in range(start, len(full_ids)):
        pred_pos = idx - 1
        tok_id = full_ids[idx]
        total_lp += float(logprobs[0, pred_pos, tok_id].item())
    return total_lp
