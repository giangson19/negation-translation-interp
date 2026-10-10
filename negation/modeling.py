from __future__ import annotations

import re
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from negation.common import TRANSLATE_PROMPTS


def _apply_chat_template(tokenizer, messages, **kwargs):
    """Apply the chat template with thinking disabled when supported."""
    kwargs.setdefault("tokenize", True)
    try:
        out = tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        out = tokenizer.apply_chat_template(messages, **kwargs)
    # Some tokenizers (esp. multimodal/processor-wrapped) return a BatchEncoding
    # or a nested list [[ids]] rather than a flat list[int]. Normalize to list[int].
    if hasattr(out, "get") and "input_ids" in out:
        out = out["input_ids"]
    if hasattr(out, "tolist"):
        out = out.tolist()
    if isinstance(out, list) and out and isinstance(out[0], list):
        out = out[0]
    return out


def _strip_think_blocks(text: str) -> str:
    """Remove completed `<think>` blocks from generated text."""
    return re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL).strip()


# Hook helpers (used by intervention scripts)

def _get_hidden_states(out):
    """Get hidden states from a layer output."""
    return out[0] if isinstance(out, tuple) else out


def _replace_hidden_states(out, new_hidden):
    """Replace hidden states in a layer output."""
    if isinstance(out, tuple):
        return (new_hidden,) + out[1:]
    return new_hidden


# Model loading

def get_decoder_layers(model):
    """Return decoder layers for supported model layouts."""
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
    if lang not in TRANSLATE_PROMPTS:
        raise ValueError(f"Unsupported target language: {lang}")
    template = TRANSLATE_PROMPTS[lang]
    return template.format(sentence=sentence)


def make_chat_ids(tokenizer, sentence: str, target_prefix: str = "", lang: str = "vi") -> list[int]:
    """Build token IDs for a translation prompt."""
    user_message = make_prompt(sentence, lang=lang)
    messages = [{"role": "user", "content": user_message}]
    ids = list(_apply_chat_template(tokenizer, messages, add_generation_prompt=True))
    if target_prefix:
        prefix_ids = tokenizer.encode(target_prefix, add_special_tokens=False)
        ids = ids + prefix_ids
    return ids
