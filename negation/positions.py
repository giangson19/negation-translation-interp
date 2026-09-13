"""Shared position-finding utilities for source sentences in translation prompts."""
from __future__ import annotations

from typing import Optional

from negation.common import Example

PROMPT_PREFIX = "Translate the following sentence into Vietnamese. Only output the translation.\n\nSentence: "

PROMPT_PREFIXES = {
    "vi": "Translate the following sentence into Vietnamese. Only output the translation.\n\nSentence: ",
    "fr": "Translate the following sentence into French. Only output the translation.\n\nSentence: ",
    "zh": "Translate the following sentence into Chinese. Only output the translation.\n\nSentence: ",
    "en": "Translate the following sentence into English. Only output the translation.\n\nSentence: ",
}


def get_prompt_prefix(lang: str = "vi") -> str:
    return PROMPT_PREFIXES.get(lang, PROMPT_PREFIX)


def extract_target_prefix(ex: Example, neg_marker: str) -> str | None:
    """Extract Vietnamese subject prefix from expected_negative_vi (part before không).

    For "Cô ấy không thích cà phê.", with neg_marker "không",
    returns "Cô ấy" -- the part before the negation marker.
    """
    text = ex.expected_negative_vi
    marker = neg_marker.strip()
    idx = text.find(marker)
    if idx < 0:
        return None
    return text[:idx].strip()


def extract_target_prefix_generic(expected_negative: str, neg_marker: str) -> str | None:
    """Extract target-language subject prefix from expected negative translation.

    Returns the part before the negation marker.
    """
    marker = neg_marker.strip()
    idx = expected_negative.find(marker)
    if idx < 0:
        return None
    return expected_negative[:idx].strip()


def _apply_chat_template_ids(tokenizer, msgs) -> list[int]:
    # Gemma/Llama return list[int]; Qwen3.5 returns BatchEncoding (dict).
    out = tokenizer.apply_chat_template(msgs, add_generation_prompt=True)
    if hasattr(out, "get") and "input_ids" in out:
        return list(out["input_ids"])
    return list(out)


def token_span_for_source(tokenizer, sentence: str, target_prefix: str = "", lang: str = "vi") -> tuple[list[int], int, int]:
    """Tokenize the full prompt with chat template and return (prompt_ids, src_start, src_end).

    Uses the chat template so the model sees on-distribution input.
    If target_prefix is provided, it is appended after the model turn marker.
    """
    prompt_prefix = get_prompt_prefix(lang)
    user_content = prompt_prefix + sentence
    msgs = [{"role": "user", "content": user_content}]
    full_ids = _apply_chat_template_ids(tokenizer, msgs)

    # Find source span by comparing with prompt that has no sentence.
    ref_msgs = [{"role": "user", "content": prompt_prefix}]
    ref_ids = _apply_chat_template_ids(tokenizer, ref_msgs)

    tail_len = 0
    for i in range(1, min(len(ref_ids), len(full_ids)) + 1):
        if ref_ids[-i] == full_ids[-i]:
            tail_len = i
        else:
            break

    src_start = len(ref_ids) - tail_len
    src_end = len(full_ids) - tail_len

    prompt_ids = full_ids
    if target_prefix:
        prefix_ids = tokenizer.encode(target_prefix, add_special_tokens=False)
        prompt_ids = prompt_ids + prefix_ids

    return prompt_ids, src_start, src_end


SOURCE_NEG_TOKENS = {
    "en": ("not", "n't", "cannot"),
    "vi": ("không",),
    "fr": ("pas", "ne", "n'"),
    "zh": ("不", "没"),
}

# Languages whose negation markers form standalone whitespace-delimited words —
# substring matching produces false positives (fr "ligne" contains "ne";
# "passage" contains "pas"). Use exact-token match for these.
_WORD_LEVEL_LANGS = {"en", "vi", "fr"}

# CJK-style languages where a negation marker may be tokenized together with
# the following verb into a single token (e.g. "不高", "不好"). Substring
# matching is required and expected.
_CJK_NEG_LANGS = {"zh"}


def _neg_match_word_level(tok_txt: str, targets: tuple[str, ...]) -> bool:
    """Match negation token at word level. Accepts:
    - exact match after strip (e.g. "ne", "pas", "not", "không")
    - elision-prefix match ("n'annote" starts with "n'")
    """
    stripped = tok_txt.strip().lower()
    if not stripped:
        return False
    if stripped in targets:
        return True
    # Elision: token like "n'annote" for fr, or "can't"/"don't" for en.
    for t in targets:
        if t.endswith("'") and stripped.startswith(t):
            return True
        if t.startswith("n't") and stripped.endswith(t):
            return True
    return False


def find_negation_token_pos(tokenizer, prompt_ids: list[int], src_start: int, src_end: int, source_lang: str = "en") -> Optional[int]:
    """Find the position of the negation token in the source span.

    Word-level languages (en/vi/fr) use exact-token / elision matching to
    avoid substring false positives ("ligne" contains "ne", "passage" contains
    "pas"). Includes a two-token lookahead for split elisions like FR
    "n'annote" → [' n', "'", 'ann', ...]: returns the "'" position so the
    following token is treated as the verb. CJK (zh) uses substring matching
    because negation is often merged with the verb into one token (不高, 不好).
    """
    targets = SOURCE_NEG_TOKENS.get(source_lang, ("not", "n't", "cannot"))
    word_level = source_lang in _WORD_LEVEL_LANGS
    for i in range(src_start, src_end):
        tok_txt = tokenizer.decode([prompt_ids[i]]).lower()
        if word_level:
            if _neg_match_word_level(tok_txt, targets):
                return i
            # Split elision lookahead: current token strips to "n" and next
            # token is "'" — treat as fr "n'" split across two tokens. Return
            # the apostrophe position; the verb follows immediately.
            if (i + 1 < src_end
                    and tok_txt.strip() == "n"
                    and tokenizer.decode([prompt_ids[i + 1]]).strip() == "'"
                    and any(t.endswith("'") for t in targets)):
                return i + 1
        else:
            if any(t in tok_txt for t in targets):
                return i
    return None


def _cjk_neg_token_has_verb(tokenizer, prompt_ids: list[int], pos: int, targets: tuple[str, ...]) -> bool:
    """True if the token at pos contains a negation char AND non-negation chars
    after it (e.g. "不高" — the verb is merged into the negation token)."""
    tok_txt = tokenizer.decode([prompt_ids[pos]])
    for t in targets:
        idx = tok_txt.find(t)
        if idx < 0:
            continue
        # Anything (non-space) after the negation marker inside the same token?
        tail = tok_txt[idx + len(t):].strip()
        if tail:
            return True
    return False


def find_main_verb_pos(tokenizer, prompt_ids: list[int], src_start: int, src_end: int, neg_pos: Optional[int], source_lang: str = "en") -> Optional[int]:
    """Find the main verb position -- first alphabetic token after negation
    (or after start). For CJK, if the negation token itself has content after
    the marker (merged "不高"), that same position IS the verb residual."""
    start = (neg_pos + 1) if neg_pos is not None else src_start
    for i in range(start, src_end):
        tok_txt = tokenizer.decode([prompt_ids[i]]).strip().lower()
        if tok_txt and tok_txt[0].isalpha() and tok_txt not in {".", ","}:
            return i
    # CJK fallback: negation token merged with verb (e.g. "不高" one token).
    if neg_pos is not None and source_lang in _CJK_NEG_LANGS:
        targets = SOURCE_NEG_TOKENS.get(source_lang, ())
        if _cjk_neg_token_has_verb(tokenizer, prompt_ids, neg_pos, targets):
            return neg_pos
    return None


def _find_token_in_span(tokenizer, prompt_ids: list[int], src_start: int, src_end: int, token_text: str) -> Optional[int]:
    """Find the position of a token within the source span whose decoded text
    matches ``token_text`` — either exactly, or as a prefix (to handle
    cross-sentence tokenization differences, e.g. NEG "écoute" as one token
    vs POS [" éc", "oute"] as two)."""
    target = token_text.strip().lower()
    if not target:
        return None
    # Prefer exact match.
    for i in range(src_start, src_end):
        tok_txt = tokenizer.decode([prompt_ids[i]]).strip().lower()
        if tok_txt == target:
            return i
    # Fallback: any token whose stripped text is a non-empty prefix of target
    # (at least 2 chars) — catches the "écoute" → " éc"+"oute" split.
    for i in range(src_start, src_end):
        tok_txt = tokenizer.decode([prompt_ids[i]]).strip().lower()
        if len(tok_txt) >= 2 and target.startswith(tok_txt):
            return i
    return None


def get_position_map(tokenizer, sentence: str, target_prefix: str = "", lang: str = "vi", source_lang: str = "en",
                     pair_negative: Optional[str] = None) -> dict[str, int | list[int] | None]:
    """Build a map of semantic positions for a source sentence.

    Args:
        lang: target language (determines prompt prefix / translation direction)
        source_lang: source language (determines which negation tokens to look for)
        pair_negative: the paired negative sentence. When processing a positive
            sentence (no negation marker found), the verb is identified from the
            negative sentence and then located in the positive sentence's token
            stream.  This avoids the fallback of picking the first alphabetic
            token, which would land on the subject rather than the verb.

    Returns dict with keys:
        prompt_ids, source_start, source_end,
        negation_token, main_verb, final_source_token, last_source_before_generation
    """
    prompt_ids, src_start, src_end = token_span_for_source(tokenizer, sentence, target_prefix, lang=lang)
    neg_pos = find_negation_token_pos(tokenizer, prompt_ids, src_start, src_end, source_lang=source_lang)
    main_verb_pos = find_main_verb_pos(tokenizer, prompt_ids, src_start, src_end, neg_pos, source_lang=source_lang)

    # If no negation found (positive sentence) and we have the paired negative,
    # find the verb from the negative sentence and locate it in this sentence.
    if neg_pos is None and pair_negative is not None:
        neg_ids, neg_start, neg_end = token_span_for_source(tokenizer, pair_negative, target_prefix, lang=lang)
        neg_neg_pos = find_negation_token_pos(tokenizer, neg_ids, neg_start, neg_end, source_lang=source_lang)
        neg_verb_pos = find_main_verb_pos(tokenizer, neg_ids, neg_start, neg_end, neg_neg_pos, source_lang=source_lang)
        if neg_verb_pos is not None:
            verb_text = tokenizer.decode([neg_ids[neg_verb_pos]]).strip()
            found = _find_token_in_span(tokenizer, prompt_ids, src_start, src_end, verb_text)
            if found is not None:
                main_verb_pos = found

    final_source = src_end - 1
    return {
        "prompt_ids": prompt_ids,
        "source_start": src_start,
        "source_end": src_end,
        "negation_token": neg_pos,
        "main_verb": main_verb_pos,
        "final_source_token": final_source,
        "last_source_before_generation": final_source,
    }
