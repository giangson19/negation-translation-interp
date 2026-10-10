from __future__ import annotations

import re
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from negation.common import TRANSLATE_PROMPTS


def _apply_chat_template(tokenizer, messages, **kwargs):
    """Apply chat template, disabling thinking mode for models that support it (e.g., Qwen3)."""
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
    if lang not in TRANSLATE_PROMPTS:
        raise ValueError(f"Unsupported target language: {lang}")
    template = TRANSLATE_PROMPTS[lang]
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
