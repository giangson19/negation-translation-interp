"""Structured per-language negation detection.

Returns marker identity, position, and type — not just a boolean.
Each language has its own detector to handle language-specific nuances:
  - EN: not, n't, no, never
  - VI: không, chưa, chẳng, chả, đâu, không hề, đừng
  - FR: ne…pas (discontinuous), jamais, plus, rien, personne; excludes expletive ne
  - ZH: 不, 没, 没有, 别, 未
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class NegationMatch:
    """Result of negation detection in a string."""
    detected: bool
    marker: str          # the actual marker found (e.g. "không", "pas", "不")
    char_start: int      # character offset of the marker in the text
    char_end: int        # character end offset
    marker_type: str     # regime label (e.g. "khong", "ne_pas", "bu")

    @staticmethod
    def none() -> "NegationMatch":
        return NegationMatch(detected=False, marker="", char_start=-1,
                             char_end=-1, marker_type="")


# English

# Ordered longest-first so multi-word markers match before their substrings.
_EN_MARKERS = [
    (r"\bcannot\b", "not"),
    (r"\bcan't\b", "n't"),
    (r"\bwon't\b", "n't"),
    (r"\bdon't\b", "n't"),
    (r"\bdoesn't\b", "n't"),
    (r"\bisn't\b", "n't"),
    (r"\baren't\b", "n't"),
    (r"\bwasn't\b", "n't"),
    (r"\bweren't\b", "n't"),
    (r"\bhasn't\b", "n't"),
    (r"\bhaven't\b", "n't"),
    (r"\bhadn't\b", "n't"),
    (r"\bcouldn't\b", "n't"),
    (r"\bshouldn't\b", "n't"),
    (r"\bwouldn't\b", "n't"),
    (r"\bmustn't\b", "n't"),
    (r"\bneedn't\b", "n't"),
    (r"n't\b", "n't"),            # catch-all for any contraction
    (r"\bnot\b", "not"),
    (r"\bnever\b", "never"),
    (r"\bno\b", "no"),
    (r"\bnone\b", "none"),
    (r"\bnothing\b", "nothing"),
    (r"\bnobody\b", "nobody"),
    (r"\bnowhere\b", "nowhere"),
    (r"\bneither\b", "neither"),
]


def detect_en(text: str) -> NegationMatch:
    """Detect English negation. Returns first match."""
    for pattern, marker_type in _EN_MARKERS:
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            return NegationMatch(
                detected=True, marker=m.group(),
                char_start=m.start(), char_end=m.end(),
                marker_type=marker_type,
            )
    return NegationMatch.none()


# Vietnamese

# Ordered longest-first: "không hề" before "không".
_VI_MARKERS = [
    (r"\bkhông hề\b", "khong_he"),
    (r"\bkhông thể\b", "khong_the"),
    (r"\bkhông\b", "khong"),
    (r"\bchưa\b", "chua"),
    (r"\bchẳng\b", "chang"),
    (r"\bchả\b", "cha"),
    (r"\bđừng\b", "dung"),
    (r"\bđâu\b", "dau"),
]


def detect_vi(text: str) -> NegationMatch:
    """Detect Vietnamese negation. Returns first match."""
    for pattern, marker_type in _VI_MARKERS:
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            return NegationMatch(
                detected=True, marker=m.group(),
                char_start=m.start(), char_end=m.end(),
                marker_type=marker_type,
            )
    return NegationMatch.none()


# French

# French negation is discontinuous: ne…pas, ne…jamais, ne…plus, etc.
# We locate "pas" (or jamais/plus/rien/personne) as the primary marker,
# then verify "ne"/"n'" precedes it (to exclude expletive ne).

_FR_NEG_ADVERBS = [
    (r"\bpas\b", "pas"),
    (r"\bjamais\b", "jamais"),
    (r"\bplus\b", "plus"),
    (r"\brien\b", "rien"),
    (r"\bpersonne\b", "personne"),
    (r"\baucune?\b", "aucun"),
    (r"\bni\b", "ni"),              # ne ... ni ... ni correlative
]

# Prefix negator "non" (e.g. "non formés", "non compris"). Requires a word
# after; excludes bare interjection "non" and "non-" hyphenated compounds.
_FR_NON_PREFIX = re.compile(r"\bnon\s+\w", re.IGNORECASE)

# Expletive-ne contexts: after these, "ne" is not genuinely negating.
_FR_EXPLETIVE_CONTEXTS = re.compile(
    r"\b(?:avant\s+qu|craindre\s+qu|de\s+peur\s+qu|empêcher\s+qu|"
    r"à\s+moins\s+qu|sans\s+qu)", re.IGNORECASE
)


def detect_fr(text: str) -> NegationMatch:
    """Detect French negation. Locates the post-verbal marker (pas, jamais, etc.)
    and verifies that ne/n' precedes it. Excludes expletive ne contexts."""
    for pattern, marker_type in _FR_NEG_ADVERBS:
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            # Check for preceding ne/n' — look back from the marker position
            prefix = text[:m.start()]
            has_ne = bool(re.search(r"\bn[e']?\s*$", prefix, re.IGNORECASE)
                         or re.search(r"\bn[e']\s+\w+\s*$", prefix, re.IGNORECASE)
                         or re.search(r"\bne\b", prefix, re.IGNORECASE)
                         or "n'" in prefix.lower())
            # Even without explicit ne (colloquial), "pas" alone can negate
            # But for our regime we require ne…pas
            if has_ne:
                # Exclude expletive ne
                if _FR_EXPLETIVE_CONTEXTS.search(text[:m.start()]):
                    continue
                return NegationMatch(
                    detected=True, marker=m.group(),
                    char_start=m.start(), char_end=m.end(),
                    marker_type=f"ne_{marker_type}",
                )
            # Colloquial (ne dropped) — still detect but mark differently
            if marker_type == "pas":
                return NegationMatch(
                    detected=True, marker=m.group(),
                    char_start=m.start(), char_end=m.end(),
                    marker_type="pas_colloquial",
                )
    # Fallback: "non" prefix ("non formés", "non compris").
    m = _FR_NON_PREFIX.search(text)
    if m:
        return NegationMatch(
            detected=True, marker="non",
            char_start=m.start(), char_end=m.start() + 3,
            marker_type="non_prefix",
        )
    return NegationMatch.none()


# Chinese

# Ordered longest-first: "没有" before "没".
# NOTE: single-char markers (不/没/别/未) will false-fire on compound words
# (未来, 特别, 不同, ...). We accept that for the naturalistic pipeline the
# LLM judge (Prompt A/B) is authoritative; regex is retained for source-side
# labeling and minimal-pair Criteria 1 where compounds are rare.
_ZH_MARKERS = [
    ("并非", "bingfei"),   # 并非 = "is not / by no means"
    ("未必", "weibi"),     # 未必 = "not necessarily"
    ("没有", "meiyou"),
    ("不能", "buneng"),
    ("不可以", "bukeyi"),
    ("不会", "buhui"),
    ("无法", "wufa"),
    ("不了", "buliao"),
    ("不", "bu"),
    ("没", "mei"),
    ("别", "bie"),
    ("未", "wei"),
    ("勿", "wu"),          # imperative "don't"
    ("毋", "wu2"),         # formal "not"
]


def detect_zh(text: str) -> NegationMatch:
    """Detect Chinese negation. Returns first match (longest-first ordering)."""
    for marker_str, marker_type in _ZH_MARKERS:
        idx = text.find(marker_str)
        if idx >= 0:
            return NegationMatch(
                detected=True, marker=marker_str,
                char_start=idx, char_end=idx + len(marker_str),
                marker_type=marker_type,
            )
    return NegationMatch.none()


# Dispatcher

_DETECTORS = {
    "en": detect_en,
    "vi": detect_vi,
    "fr": detect_fr,
    "zh": detect_zh,
}


def _normalize_apostrophes(text: str) -> str:
    """Fold curly apostrophes to ASCII so contraction regexes match.

    Why: Gemma-3-1B-IT (and other models) emit U+2019 `’` in `doesn’t`,
    `don’t`, `n’`, etc. The EN and FR regexes require ASCII `'`; without
    this fold, criteria1 under-counts polarity flips by tens of pp on VI/FR/ZH
    → EN and drops FR ne…pas detection when `n’` is emitted.
    """
    if not isinstance(text, str):
        return ""
    return text.replace("\u2019", "'").replace("\u2018", "'")


def detect_negation(text: str, lang: str) -> NegationMatch:
    """Detect negation in text for the given language.

    Returns a NegationMatch with marker identity, character position, and type.
    For backward compatibility, `match.detected` is equivalent to the old
    `contains_negation_marker(text, lang)`.
    """
    detector = _DETECTORS.get(lang)
    if detector is None:
        raise ValueError(f"No negation detector for language: {lang}")
    return detector(_normalize_apostrophes(text))
