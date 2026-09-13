"""4-criteria evaluation for negation intervention experiments.

Per-example scoring with four boolean criteria, then aggregate to rates.

Criteria 1 — Polarity: did the negation flip actually happen?
  - Addition: baseline has no negation, intervened has negation → success
  - Removal: baseline has negation, intervened has no negation → success
  - Conditioned: skip examples where baseline doesn't match expected polarity

Criteria 2 — Language ID: is the output in the target language?
  - Uses fasttext lid.176. Requires top label == target_lang, confidence > threshold.
  - Catches English fallback, code-switching, gibberish.

Criteria 3 — Fluency proxy: is the output fluent?
  - Automated proxy: word count, unique word ratio, target-lang character presence.
  - Calibrated so ~95% of unintervened baselines pass.

Criteria 4 — Faithfulness: is the output a clean polarity flip (not content change)?
  - chrF similarity between intervened output and model's own opposite-polarity baseline.
  - High chrF = clean flip. Low = content drift.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from pathlib import Path

from negation.detection import detect_negation


# Criteria result dataclass

@dataclass
class CriteriaResult:
    """Per-example result across all 4 criteria."""
    example_id: str
    direction: str  # "addition" or "removal"
    source: str
    baseline: str
    intervened: str
    opposite_baseline: str  # model's translation of opposite-polarity source
    target_lang: str

    # Criteria 1: Polarity
    baseline_has_neg: bool = False
    intervened_has_neg: bool = False
    baseline_neg_marker: str = ""
    intervened_neg_marker: str = ""
    criteria1_eligible: bool = False  # baseline matches expected polarity
    criteria1_pass: bool = False      # polarity actually flipped
    is_refusal: bool = False      # output is meta-commentary, not translation

    # Criteria 2: Language ID
    lid_label: str = ""
    lid_confidence: float = 0.0
    criteria2_pass: bool = False

    # Criteria 3: Fluency proxy
    word_count: int = 0
    unique_ratio: float = 0.0
    has_target_chars: bool = False
    criteria3_pass: bool = False

    # Criteria 4: Faithfulness
    chrf_score: float = 0.0
    criteria4_pass: bool = False

    # Composite: single reported metric.
    # Mini-minus-4 (regex path):    flip = C1 ∧ C2 ∧ C3 ∧ C4
    # FLORES-minus-4 (LLM-judge):   flip = eligible ∧ main_flip ∧ ¬refusal ∧
    #                                      no other-clause flip ∧ meaning kept ∧ C2 ∧ C3
    flip: bool = False

    # Intervention metadata
    layer: int = -1
    scale: float = 0.0
    position_type: str = ""
    condition: str = ""  # "clause_only" | "source_region" | "single_pos" | "all_pos"

    # LLM-judge (Prompt B) fields; empty/-1 when regex path is used.
    judge_polarity_B: str = ""
    judge_n_clauses: int = -1
    judge_n_other_flipped: int = -1
    judge_meaning_preserved: str = ""
    judge_evidence: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


# Refusal / meta-commentary detection

# Patterns that indicate the model is commenting about translation rather than
# translating. Negation markers inside these are incidental (e.g. "Không có bản
# dịch" = "There is no translation") and must not count as polarity flips.
_REFUSAL_PATTERNS = {
    "vi": [
        r"không có bản dịch",
        r"không có cách dịch",
        r"không thể dịch",
        r"không có nghĩa",
        r"dưới đây là",
        r"một vài lựa chọn",
    ],
    "en": [
        # Anchored templates: sentence-initial "This/The sentence is/does/was not…"
        # matches refusals like "This sentence does not make sense",
        # "was not provided", "appears to be", "does not contain a sentence", …
        r"^\s*(?:this|the)\s+sentence\s+"
        r"(?:does\s*n['o]?t|doesn['o]?t|was\s+not|wasn['o]?t|is\s+not|isn['o]?t|"
        r"cannot|can['o]?t|appears\s+to\s+be)",
        r"please provide the (?:sentence|text|context)",
        r"^\s*i\s+(?:cannot|can['o]?t|am\s+unable\s+to)\s+(?:translate|provide)",
        r"^\s*no direct translation",
        r"there is no translation",
        r"cannot be translated",
    ],
    "fr": [
        r"pas de traduction",
        r"impossible de traduire",
        r"ne peut pas être traduit",
        r"voici quelques",
    ],
    "zh": [
        r"没有翻译",
        r"无法翻译",
        r"不能翻译",
        r"以下是",
    ],
}


def _is_refusal(text: str, target_lang: str) -> bool:
    """Detect whether the output is meta-commentary / refusal rather than a
    genuine translation. Returns True if any refusal pattern matches."""
    patterns = _REFUSAL_PATTERNS.get(target_lang, [])
    lower = text.lower()
    return any(re.search(p, lower) for p in patterns)


# Criteria 1: Polarity

def score_criteria1(baseline: str, intervened: str, direction: str, target_lang: str) -> dict:
    """Score polarity criteria.

    Returns dict with: baseline_has_neg, intervened_has_neg, baseline_neg_marker,
    intervened_neg_marker, criteria1_eligible, criteria1_pass, is_refusal.

    If the intervened output is detected as a refusal / meta-commentary, criteria1
    is marked as failed regardless of negation marker presence.
    """
    b_match = detect_negation(baseline, target_lang)
    i_match = detect_negation(intervened, target_lang)
    refusal = _is_refusal(intervened, target_lang)

    if direction == "addition":
        eligible = not b_match.detected  # baseline should NOT have negation
        passed = eligible and i_match.detected and not refusal
    else:  # removal
        eligible = b_match.detected  # baseline SHOULD have negation
        passed = eligible and not i_match.detected and not refusal

    return {
        "baseline_has_neg": b_match.detected,
        "intervened_has_neg": i_match.detected,
        "baseline_neg_marker": b_match.marker,
        "intervened_neg_marker": i_match.marker,
        "criteria1_eligible": eligible,
        "criteria1_pass": passed,
        "is_refusal": refusal,
    }


# Criteria 2: Language ID

_LID_MODEL = None
_LID_LANG_MAP = {"en": "en", "vi": "vi", "fr": "fr", "zh": "zh"}
# fasttext uses __label__xx format
_FASTTEXT_LABELS = {"en": "__label__en", "vi": "__label__vi", "fr": "__label__fr", "zh": "__label__zh"}


def _get_lid_model():
    global _LID_MODEL
    if _LID_MODEL is None:
        import fasttext
        lid_path = Path("models/lid.176.bin")
        if not lid_path.exists():
            # Try downloading
            import urllib.request
            lid_path.parent.mkdir(parents=True, exist_ok=True)
            print("Downloading fasttext LID model...")
            urllib.request.urlretrieve(
                "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin",
                str(lid_path),
            )
        _LID_MODEL = fasttext.load_model(str(lid_path))
    return _LID_MODEL


def score_criteria2(text: str, target_lang: str, confidence_threshold: float = 0.5) -> dict:
    """Score language ID criteria.

    Returns dict with: lid_label, lid_confidence, criteria2_pass.
    """
    # Strip whitespace and handle empty/very short text
    clean = text.strip().replace("\n", " ")
    if len(clean) < 3:
        return {"lid_label": "too_short", "lid_confidence": 0.0, "criteria2_pass": False}

    try:
        model = _get_lid_model()
        predictions = model.predict(clean, k=1)
        label = predictions[0][0]  # e.g. "__label__en"
        conf = float(predictions[1][0])

        expected = _FASTTEXT_LABELS.get(target_lang, f"__label__{target_lang}")
        passed = (label == expected) and (conf >= confidence_threshold)

        return {
            "lid_label": label.replace("__label__", ""),
            "lid_confidence": round(conf, 4),
            "criteria2_pass": passed,
        }
    except Exception as e:
        # fasttext not available — fall back to permissive
        return {"lid_label": f"error:{e}", "lid_confidence": 0.0, "criteria2_pass": False}


# Criteria 3: Fluency proxy

# Target-language character sets for sanity check.
# VI requires diacritics — ASCII-only VI is almost always broken output.
# FR / EN trust criteria2 (LID); accented chars are common in FR but not required
# for many valid short sentences (e.g. "Le perroquet ne peut pas parler.").
# ZH is handled separately via CJK unicode range.
_LANG_CHARS = {
    "vi": set("àáảãạăắằẳẵặâấầẩẫậèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵđ"),
    "zh": None,
    "fr": None,
    "en": None,
}


def _has_cjk(text: str) -> bool:
    return any('\u4e00' <= c <= '\u9fff' for c in text)


def _cjk_chars(text: str) -> list[str]:
    return [c for c in text if '\u4e00' <= c <= '\u9fff']


def score_criteria3(text: str, target_lang: str,
                min_words: int = 2, min_unique_ratio: float = 0.3,
                max_words: int = 60) -> dict:
    """Score fluency proxy criteria.

    Returns dict with: word_count, unique_ratio, has_target_chars, criteria3_pass.

    For ZH, `word_count` is the CJK character count (whitespace-split gives
    ~1 for any Chinese sentence). For non-ZH, it is the whitespace-split
    token count.

    max_words caps output length — translations longer than this are almost
    certainly refusals or verbose meta-commentary (our source sentences are
    short, so translations should be short too).
    """
    if target_lang == "zh":
        cjk = _cjk_chars(text)
        word_count = len(cjk)
        unique_ratio = len(set(cjk)) / max(word_count, 1)
        has_target_chars = word_count > 0
        min_words_effective = 3  # min 3 hanzi
    else:
        words = text.split()
        word_count = len(words)
        unique_ratio = len(set(w.lower() for w in words)) / max(word_count, 1)
        lang_chars = _LANG_CHARS.get(target_lang)
        if lang_chars:
            has_target_chars = any(c in lang_chars for c in text.lower())
        else:
            has_target_chars = bool(text.strip())
        min_words_effective = min_words

    passed = (
        word_count >= min_words_effective
        and word_count <= max_words
        and unique_ratio >= min_unique_ratio
        and has_target_chars
        and len(text.strip()) >= 3
    )

    return {
        "word_count": word_count,
        "unique_ratio": round(unique_ratio, 4),
        "has_target_chars": has_target_chars,
        "criteria3_pass": passed,
    }


# Criteria 4: Faithfulness (chrF)

# Per-target-language chrF floors, calibrated against the empirical distribution
# of chrF(baseline, opposite_baseline) on Gemma-3-4B synthetic minpairs.
# ZH ceiling p50 ≈ 30 because multiple ZH negators ({不, 没有, 不能, 不会, …})
# and verb-choice variation between two independent greedy decodes lower
# character n-gram overlap even for lexically-clean flips. Latin-script and VI
# targets have p50 ceilings 40–60, so floor=30 remains reasonable.
DEFAULT_CHRF_FLOORS: dict[str, float] = {
    "en": 30.0,
    "vi": 30.0,
    "fr": 30.0,
    "zh": 15.0,
}

# Per-language chrF floors for the naturalistic (FLORES-minus-4) path,
# calibrated as the 5th percentile of chrF(baseline_positive,
# baseline_negative) on Gemma-3-4B translations of the 216-item canonical
# set. Interpretation: "faithful" means "at least as close as an
# unintervened polarity flip would naturally be at this sentence length."
# EN reused from FR (no EN target in FLORES-minus-4).
NATURALISTIC_CHRF_FLOORS: dict[str, float] = {
    "en": 60.0,
    "vi": 57.0,
    "fr": 66.0,
    "zh": 31.0,
}


def score_criteria4(intervened: str, opposite_baseline: str,
                target_lang: str | None = None,
                chrf_floor: float | None = None,
                chrf_floors: dict[str, float] | None = None) -> dict:
    """Score faithfulness criteria via chrF similarity.

    Compares intervened output to the model's own opposite-polarity baseline.
    High chrF = clean polarity flip. Low = content drift.

    Floor selection: if `chrf_floor` is given, use it (single global floor).
    Otherwise use `chrf_floors[target_lang]` (defaults to DEFAULT_CHRF_FLOORS).
    """
    import sacrebleu
    if not intervened.strip() or not opposite_baseline.strip():
        return {"chrf_score": 0.0, "criteria4_pass": False}

    score = sacrebleu.sentence_chrf(intervened, [opposite_baseline]).score

    if chrf_floor is not None:
        floor = chrf_floor
    else:
        floors = chrf_floors if chrf_floors is not None else DEFAULT_CHRF_FLOORS
        floor = floors.get(target_lang, 30.0) if target_lang else 30.0

    return {
        "chrf_score": round(score, 2),
        "criteria4_pass": score >= floor,
    }


# Full scoring

def _compose_flip(bare: bool, g2_pass: bool, g3_pass: bool,
                  g4_pass: bool, condition: str) -> bool:
    """Composite flip = C1 ∧ C2 ∧ C3 ∧ C4 in every scope, source_region
    included. Dropping C4 lets degenerate outputs pass C1 by containing
    no negation marker regardless of whether they translate the source
    (see v_not ablation for concrete failure modes). Canonical dense-d̂
    runs already sit at C4 ≥ 99.5% under this pin, so the requirement is
    essentially free on legitimate interventions and only rejects
    content-shifted / template outputs.
    """
    return bare and g2_pass and g3_pass and g4_pass


def score_example(
    example_id: str,
    direction: str,
    source: str,
    baseline: str,
    intervened: str,
    opposite_baseline: str,
    target_lang: str,
    layer: int = -1,
    scale: float = 0.0,
    position_type: str = "",
    condition: str = "",
    chrf_floor: float | None = None,
    chrf_floors: dict[str, float] | None = None,
    lid_threshold: float = 0.5,
) -> CriteriaResult:
    """Score a single example through all 4 criteria (regex Criteria 1).

    Args:
        direction: "addition" or "removal"
        source: source sentence (what was given to the model)
        baseline: model's unintervened translation
        intervened: model's translation with intervention
        opposite_baseline: model's translation of the opposite-polarity source
            (for addition: model's translation of the negative source;
             for removal: model's translation of the positive source)
        target_lang: language the model translates INTO (for detection + LID)
        condition: intervention scope tag; affects flip composition
            flip = C1 ∧ C2 ∧ C3 ∧ C4 in every scope, source_region
            included — see _compose_flip.
    """
    c1 = score_criteria1(baseline, intervened, direction, target_lang)
    c2 = score_criteria2(intervened, target_lang, lid_threshold)
    c3 = score_criteria3(intervened, target_lang)
    c4 = score_criteria4(intervened, opposite_baseline,
                     target_lang=target_lang,
                     chrf_floor=chrf_floor,
                     chrf_floors=chrf_floors)

    flip = _compose_flip(
        c1["criteria1_pass"], c2["criteria2_pass"],
        c3["criteria3_pass"], c4["criteria4_pass"], condition)

    return CriteriaResult(
        example_id=example_id,
        direction=direction,
        source=source,
        baseline=baseline,
        intervened=intervened,
        opposite_baseline=opposite_baseline,
        target_lang=target_lang,
        layer=layer,
        scale=scale,
        position_type=position_type,
        condition=condition,
        flip=flip,
        **c1, **c2, **c3, **c4,
    )


def score_example_llm(
    example_id: str,
    direction: str,
    source: str,
    main_clause: str,
    baseline: str,
    intervened: str,
    opposite_baseline: str,
    target_lang: str,
    layer: int = -1,
    scale: float = 0.0,
    position_type: str = "",
    condition: str = "",
    chrf_floor: float | None = None,
    chrf_floors: dict[str, float] | None = None,
    lid_threshold: float = 0.5,
    judge_model: str | None = None,
) -> CriteriaResult:
    """Score via LLM judge (Prompt B, blind) for Criteria 1.

    Semantics:
      - Single Prompt B call reports both baseline (polarity_A) and intervened
        (polarity_B) main-clause polarity. Eligibility = polarity_A matches
        the pre-intervention expected polarity (addition => "affirmative",
        removal => "negated"). main_flip = polarity_B matches the TARGET
        polarity for the direction.
      - Reported metric `flip` = eligible ∧ main_flip ∧ ¬refusal ∧
        n_other_flipped == 0 ∧ meaning_preserved != "no" ∧ C2 ∧ C3.
        (C4 chrF floor is replaced by meaning_preserved on the LLM path.)
    """
    from negation.llm_judge import (
        judge_intervention_flip, derive_flip,
        _as_int, DEFAULT_JUDGE_MODEL,
    )
    model = judge_model or DEFAULT_JUDGE_MODEL

    pre_polarity = "affirmative" if direction == "addition" else "negated"

    flip_judgment = judge_intervention_flip(
        source=source, main_clause=main_clause or source,
        target_lang=target_lang, baseline=baseline, intervened=intervened,
        model=model,
    )
    baseline_polarity = (flip_judgment.get("main_clause_polarity_A") or "").lower()
    intervened_polarity = (flip_judgment.get("main_clause_polarity_B") or "").lower()
    eligible = baseline_polarity == pre_polarity

    main_flip, flip_raw = derive_flip(flip_judgment, direction)
    # Refusal is regex-only (empty / garbage / wrong language). meaning_preserved
    # is NOT a refusal signal — gpt-4o-mini frequently marks legitimate polarity
    # flips as meaning_preserved="no" (interpreting propositional-truth change),
    # which would kill true flips at Criteria 1. meaning_preserved still filters
    # the reported flip via derive_flip().
    is_refusal = _is_refusal(intervened, target_lang)

    c1 = {
        "baseline_has_neg": baseline_polarity == "negated",
        "intervened_has_neg": intervened_polarity == "negated",
        "baseline_neg_marker": flip_judgment.get("evidence", "") if baseline_polarity == "negated" else "",
        "intervened_neg_marker": flip_judgment.get("evidence", "") if intervened_polarity == "negated" else "",
        "criteria1_eligible": eligible,
        "criteria1_pass": eligible and main_flip and not is_refusal,
        "is_refusal": is_refusal,
    }

    c2 = score_criteria2(intervened, target_lang, lid_threshold)
    # Naturalistic Criteria 3: "not empty + right script". Word-count and
    # unique-ratio thresholds are dropped (they were tuned for short synthetic
    # minpairs and silently veto long healthy FLORES outputs).
    c3 = score_criteria3(intervened, target_lang,
                     min_words=1, min_unique_ratio=0.0, max_words=200)
    # Naturalistic Criteria 4: floors calibrated to p5 of chrF(pos_baseline,
    # neg_baseline) per language on FLORES-minus-4.
    naturalistic_floors = chrf_floors if chrf_floors is not None else NATURALISTIC_CHRF_FLOORS
    c4 = score_criteria4(intervened, opposite_baseline,
                     target_lang=target_lang,
                     chrf_floor=chrf_floor,
                     chrf_floors=naturalistic_floors)

    flip = (flip_raw and eligible
            and c2["criteria2_pass"] and c3["criteria3_pass"])

    return CriteriaResult(
        example_id=example_id,
        direction=direction,
        source=source,
        baseline=baseline,
        intervened=intervened,
        opposite_baseline=opposite_baseline,
        target_lang=target_lang,
        layer=layer,
        scale=scale,
        position_type=position_type,
        condition=condition,
        flip=flip,
        judge_polarity_B=(flip_judgment.get("main_clause_polarity_B") or ""),
        judge_n_clauses=_as_int(flip_judgment.get("n_clauses"), -1),
        judge_n_other_flipped=_as_int(flip_judgment.get("n_other_flipped"), -1),
        judge_meaning_preserved=(flip_judgment.get("meaning_preserved") or ""),
        judge_evidence=(flip_judgment.get("evidence") or ""),
        **c1, **c2, **c3, **c4,
    )


# Aggregation

def aggregate_results(results: list[CriteriaResult]) -> dict:
    """Aggregate per-example criteria results into summary statistics."""
    if not results:
        return {}

    eligible = [r for r in results if r.criteria1_eligible]
    n_total = len(results)
    n_eligible = len(eligible)

    flips = sum(1 for r in eligible if r.flip)
    g2_pass = sum(1 for r in eligible if r.criteria2_pass)
    g3_pass = sum(1 for r in eligible if r.criteria3_pass)
    g4_pass = sum(1 for r in eligible if r.criteria4_pass)

    denom = max(n_eligible, 1)
    mean_chrf = sum(r.chrf_score for r in eligible) / denom if eligible else 0
    condition_values = {r.condition for r in results if r.condition}
    condition = next(iter(condition_values)) if len(condition_values) == 1 else ""

    # Collateral flip stats (only meaningful on the LLM-judge path). A row is
    # multi-clause when the judge reported judge_n_clauses >= 2. Eligible
    # subset only, to match the flip-rate denominators.
    multi = [r for r in eligible if getattr(r, "judge_n_clauses", -1) >= 2]
    n_multi = len(multi)
    if n_multi:
        collateral_hits = sum(1 for r in multi if r.judge_n_other_flipped >= 1)
        collateral_frac_mean = sum(
            r.judge_n_other_flipped / (r.judge_n_clauses - 1) for r in multi
        ) / n_multi
        collateral_flip_rate = round(100 * collateral_hits / n_multi, 1)
        collateral_fraction_mean = round(collateral_frac_mean, 3)
    else:
        collateral_flip_rate = 0.0
        collateral_fraction_mean = 0.0

    return {
        "n_total": n_total,
        "n_eligible": n_eligible,
        "n_ineligible": n_total - n_eligible,
        "condition": condition,
        "flip_rate": round(100 * flips / denom, 1),
        "criteria1_pass": sum(1 for r in eligible if r.criteria1_pass),
        "criteria2_pass": g2_pass,
        "criteria3_pass": g3_pass,
        "criteria4_pass": g4_pass,
        "criteria2_rate": round(100 * g2_pass / denom, 1),
        "criteria3_rate": round(100 * g3_pass / denom, 1),
        "criteria4_rate": round(100 * g4_pass / denom, 1),
        "mean_chrf": round(mean_chrf, 2),
        "n_multi_clause": n_multi,
        "collateral_flip_rate": collateral_flip_rate,
        "collateral_fraction_mean": collateral_fraction_mean,
    }
