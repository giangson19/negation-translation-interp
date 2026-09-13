"""Find source spans, negation markers, and predicate positions in translation prompts."""
from __future__ import annotations

from typing import Optional

PROMPT_PREFIX = "Translate the following sentence into Vietnamese. Only output the translation.\n\nSentence: "

PROMPT_PREFIXES = {
    "vi": "Translate the following sentence into Vietnamese. Only output the translation.\n\nSentence: ",
    "fr": "Translate the following sentence into French. Only output the translation.\n\nSentence: ",
    "zh": "Translate the following sentence into Chinese. Only output the translation.\n\nSentence: ",
    "en": "Translate the following sentence into English. Only output the translation.\n\nSentence: ",
}


def get_prompt_prefix(lang: str = "vi") -> str:
    return PROMPT_PREFIXES.get(lang, PROMPT_PREFIX)


def _apply_chat_template_ids(tokenizer, msgs) -> list[int]:
    # Gemma/Llama return list[int]; Qwen3.5 returns BatchEncoding (dict).
    out = tokenizer.apply_chat_template(msgs, add_generation_prompt=True)
    if hasattr(out, "get") and "input_ids" in out:
        return list(out["input_ids"])
    return list(out)


def token_span_for_source(tokenizer, sentence: str, target_prefix: str = "", lang: str = "vi") -> tuple[list[int], int, int]:
    """Return chat-template token IDs and the source span [src_start, src_end).

    The chat template keeps the prompt in the format the model expects.
    Compare it with an empty-source prompt to locate the source sentence.
    If supplied, target_prefix is appended after the model turn marker.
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

# EN/VI/FR negators are separate words or contractions. Match whole tokens
# or elisions: substring matching would find "ne" in "ligne" and "pas" in
# "passage".
_WORD_LEVEL_LANGS = {"en", "vi", "fr"}

# Chinese negators can share a token with the following predicate ("不高",
# "不好"), so matching within the token is needed here.
_CJK_NEG_LANGS = {"zh"}


def _neg_match_word_level(tok_txt: str, targets: tuple[str, ...]) -> bool:
    """Match a whole negator or a contraction after stripping whitespace.

    Accepts exact matches such as "ne", "pas", "not", and "không", French
    elisions such as "n'annote", and English contractions ending in "n't".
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

    For EN/VI/FR, match whole tokens or elisions to avoid finding "ne" in
    "ligne" or "pas" in "passage". French "n'annote" may split into
    [' n', "'", 'ann', ...]; checking the next token catches this case.
    Return the apostrophe position so predicate lookup starts after it.
    For ZH, match within tokens because a negator and predicate can share
    one token, as in 不高 or 不好.
    """
    targets = SOURCE_NEG_TOKENS.get(source_lang, ("not", "n't", "cannot"))
    word_level = source_lang in _WORD_LEVEL_LANGS
    for i in range(src_start, src_end):
        tok_txt = tokenizer.decode([prompt_ids[i]]).lower()
        if word_level:
            if _neg_match_word_level(tok_txt, targets):
                return i
            # Handle French n' split into "n" and "'". Return the apostrophe
            # position so the next token is the first predicate candidate.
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
    """Check for content after a negator in the same token, as in "不高".

    This identifies tokens that may contain both the negator and predicate.
    """
    tok_txt = tokenizer.decode([prompt_ids[pos]])
    for t in targets:
        idx = tok_txt.find(t)
        if idx < 0:
            continue
        # Non-whitespace text after the marker may be the predicate.
        tail = tok_txt[idx + len(t):].strip()
        if tail:
            return True
    return False


def find_main_verb_pos(tokenizer, prompt_ids: list[int], src_start: int, src_end: int, neg_pos: Optional[int], source_lang: str = "en") -> Optional[int]:
    """Find the first alphabetic token after negation, or from source start.

    If that search finds nothing, check whether the CJK negation token also
    contains the predicate (for example, "不高"). In that case, return the
    negation token's position so its residual can serve as the verb residual.
    """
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
    """Find a source token matching token_text, preferring an exact match.

    If no exact match exists, accept a prefix of at least two characters.
    This handles tokenization differences between paired sentences: negative
    "écoute" may be one token while the positive uses [" éc", "oute"].
    """
    target = token_text.strip().lower()
    if not target:
        return None
    # Prefer exact match.
    for i in range(src_start, src_end):
        tok_txt = tokenizer.decode([prompt_ids[i]]).strip().lower()
        if tok_txt == target:
            return i
    # A prefix of at least two characters also matches split predicates,
    # such as "écoute" tokenized as " éc" + "oute".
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
