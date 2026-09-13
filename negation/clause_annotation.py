"""Main-clause annotation for FLORES items via an LLM.

For each (item, language), given the positive and negative texts, we ask the
LLM to split each into:
  - main clause   : the clause whose polarity differs between pos and neg
  - other clauses : subordinate / coordinate / appositive clauses (verbatim)

Design: verbatim clause text (no char offsets); per-language independently
(no cross-lang alignment); verifier failures are flagged, not dropped.

Consumers:
  - LLM-judge polarity preservation: show judge the main_clause it should
    check for negation, instead of asking about the sentence as a whole.
  - Naturalistic intervention scope: derive per-item token span for the main
    clause, use with `intervention_eval.py --position_ranges_json`.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from negation.detection import detect_negation

LANG_NAME = {"en": "English", "vi": "Vietnamese", "fr": "French", "zh": "Chinese"}

MODEL_DEFAULT = "gpt-5.6-luna"

SYSTEM = (
    "You are a linguistics annotator identifying clause structure. Follow the "
    "schema strictly and return verbatim substrings of the input sentences."
)


def prompt(lang: str, pos: str, neg: str, predicate_hint: str | None) -> str:
    lang_name = LANG_NAME.get(lang, lang.upper())
    hint_line = (f'Predicate hint (target of negation): "{predicate_hint}"\n'
                 if predicate_hint else "")
    return f"""LANGUAGE: {lang_name}
POSITIVE: "{pos}"
NEGATED:  "{neg}"
{hint_line}
TASK
Identify clause structure in each sentence.

- The MAIN clause is whichever clause carries the actual polarity difference
  between POSITIVE and NEGATED. Compare the two sentences word by word: the
  clause that gained or lost a negation marker (e.g. "not", "n't", "không",
  "ne...pas", "不"/"没") is the main clause. This can be either a matrix
  reporting frame ("Trump announced X" vs "Trump did NOT announce X") OR the
  reported/embedded clause — do not assume one over the other. Locate the flip.
- Other clauses are any remaining clauses whose polarity is unchanged.
- Return exact VERBATIM substrings. Concatenating main + other (in any order,
  ignoring whitespace and light punctuation) should reproduce the sentence.
- If the sentence has only one clause, return {{"main": <full sentence>,
  "other": []}}.

Return exactly this JSON:
{{
  "positive": {{"main": "...", "other": ["...", ...]}},
  "negative": {{"main": "...", "other": ["...", ...]}},
  "notes": "one short sentence: any edge case, or 'clean single-clause'"
}}
"""


def _normalize(s: str) -> str:
    """Lowercase, strip whitespace, drop punctuation for reconstruction check."""
    s = s.strip().lower()
    s = re.sub(r"[\s\u3000]+", " ", s)
    s = re.sub(r"[.,;:!?\"'()\[\]\-–—…“”‘’「」『』。，、；：！？（）]+", "", s)
    return s.strip()


def _contains(sentence: str, clause: str) -> bool:
    """True if clause appears as a substring of sentence after normalization."""
    return _normalize(clause) and _normalize(clause) in _normalize(sentence)


@dataclass
class ClauseAnnotation:
    main_pos: str
    main_neg: str
    other_pos: list[str]
    other_neg: list[str]
    notes: str
    flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "main_pos": self.main_pos,
            "main_neg": self.main_neg,
            "other_pos": self.other_pos,
            "other_neg": self.other_neg,
            "notes": self.notes,
            "flags": self.flags,
        }

    def n_clauses_pos(self) -> int:
        return 1 + len(self.other_pos)

    def n_clauses_neg(self) -> int:
        return 1 + len(self.other_neg)


def verify(ann: ClauseAnnotation, pos: str, neg: str, lang: str) -> list[str]:
    """Return list of flag strings; empty means clean."""
    flags: list[str] = []
    if not _contains(pos, ann.main_pos):
        flags.append("main_pos_not_substring")
    if not _contains(neg, ann.main_neg):
        flags.append("main_neg_not_substring")
    for o in ann.other_pos:
        if not _contains(pos, o):
            flags.append("other_pos_not_substring")
            break
    for o in ann.other_neg:
        if not _contains(neg, o):
            flags.append("other_neg_not_substring")
            break
    if _normalize(ann.main_pos) == _normalize(ann.main_neg):
        flags.append("main_identical_across_polarity")
    # Main-neg should contain a detectable negation marker in this language.
    m = detect_negation(ann.main_neg, lang)
    if not m.detected:
        flags.append("main_neg_no_marker_detected")
    # Main-pos should NOT contain a negation marker (or the split is wrong).
    m_pos = detect_negation(ann.main_pos, lang)
    if m_pos.detected:
        flags.append("main_pos_has_marker")
    return flags


def annotate(
    client,
    lang: str,
    pos: str,
    neg: str,
    predicate_hint: str | None = None,
    model: str = MODEL_DEFAULT,
    max_completion_tokens: int = 1400,
) -> ClauseAnnotation:
    """Call the annotator LLM once for (pos, neg) in one language.

    Returns a ClauseAnnotation with verifier flags populated. On API failure
    or unparseable output, retries once with 2x token budget. If both fail,
    returns an annotation with empty clauses and flags — never raises.
    """
    last_err: str = ""
    for attempt, budget in enumerate((max_completion_tokens, max_completion_tokens * 2)):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": prompt(lang, pos, neg, predicate_hint)},
                ],
                response_format={"type": "json_object"},
                max_completion_tokens=budget,
            )
            raw = resp.choices[0].message.content or ""
            parsed = json.loads(raw)
            break
        except Exception as e:
            last_err = f"api_error:{type(e).__name__}"
            parsed = None
            continue
    if parsed is None:
        return ClauseAnnotation(
            main_pos="", main_neg="", other_pos=[], other_neg=[],
            notes="", flags=[last_err or "api_error:Unknown"],
        )

    p = parsed.get("positive") or {}
    n = parsed.get("negative") or {}
    main_pos = (p.get("main") or "").strip()
    main_neg = (n.get("main") or "").strip()
    other_pos = [s.strip() for s in (p.get("other") or []) if s and s.strip()]
    other_neg = [s.strip() for s in (n.get("other") or []) if s and s.strip()]
    notes = (parsed.get("notes") or "").strip()

    ann = ClauseAnnotation(
        main_pos=main_pos, main_neg=main_neg,
        other_pos=other_pos, other_neg=other_neg,
        notes=notes,
    )
    ann.flags = verify(ann, pos, neg, lang)
    return ann
