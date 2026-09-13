from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

NEG_MARKERS = [" không ", " không thể ", " chẳng ", " chả ", " chưa ", " không phải "]
EN_NEG_MARKERS = [" not ", "n't ", " no ", " never ", " neither ", " nor ", " none ", " nobody ", " nothing ", " nowhere ", "cannot "]
FR_NEG_MARKERS = [" ne ", " n'", " pas ", " jamais ", " plus ", " rien ", " aucun ", " aucune ", " personne ", " nulle "]
ZH_NEG_MARKERS = ["不", "没", "没有", "不能", "不可以", "不会", "未", "别", "勿", "无法", "不了"]

TRANSLATE_PROMPT = (
    "Translate the following sentence into Vietnamese. Only output the translation.\n\n"
    "Sentence: {sentence}"
)

TRANSLATE_PROMPTS = {
    "vi": "Translate the following sentence into Vietnamese. Only output the translation.\n\nSentence: {sentence}",
    "fr": "Translate the following sentence into French. Only output the translation.\n\nSentence: {sentence}",
    "zh": "Translate the following sentence into Chinese. Only output the translation.\n\nSentence: {sentence}",
    "en": "Translate the following sentence into English. Only output the translation.\n\nSentence: {sentence}",
}

# For native pairs: source_lang → target_lang for translation prompts
TRANSLATION_TARGETS = {"en": "vi", "vi": "en", "fr": "en", "zh": "en"}


@dataclass
class Example:
    id: str
    pair_type: str
    positive: str
    negative: str
    expected_positive_vi: str
    expected_negative_vi: str


def now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def make_output_dir(experiment_name: str, model_tag: str = "", root: str = "outputs") -> Path:
    """Create timestamped output directory.

    Structure: outputs/<experiment_name>/<model_tag>/<timestamp>/
    If model_tag is empty: outputs/<experiment_name>/<timestamp>/
    """
    parts = [root, experiment_name]
    if model_tag:
        parts.append(model_tag)
    parts.append(now_tag())
    out_dir = Path(*parts)
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def save_json(path: Path, obj: Any) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def save_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def contains_negation_marker(text: str, lang: str = "vi") -> bool:
    if lang == "en":
        markers = EN_NEG_MARKERS
    elif lang == "fr":
        markers = FR_NEG_MARKERS
    elif lang == "zh":
        markers = ZH_NEG_MARKERS
    else:
        markers = NEG_MARKERS
    padded = f" {text.strip()} "
    return any(marker in padded for marker in markers)


@dataclass
class NativePair:
    """A native minimal pair from the new JSONL data."""
    positive: str
    negative: str
    predicate: str
    lang: str
    domain: str
    regime: str
    expected_marker: str
    split: str
    id: str = ""  # auto-assigned from index
    source_polarity: str = "positive"
    flores_id: int | None = None
    main_clause: str = ""  # optional; populated by FLORES-minus-4 adapter

    @property
    def pair_type(self) -> str:
        return self.regime


def load_native_pairs(lang: str, split: str, data_root: str = "data/mini-minus-4") -> list[NativePair]:
    """Load native minimal pairs from JSONL files.

    Args:
        lang: 'en', 'vi', 'fr', 'zh'
        split: 'extract' or 'eval'
        data_root: path to dataset root. Released datasets:
            - `data/mini-minus-4/<lang>/{extract,eval}.jsonl` (synthetic minpairs)
            - `data/flores-minus-4/<lang>/eval.jsonl` (naturalistic; eval only)
    """
    path = Path(data_root) / lang / f"{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"No data at {path}")
    pairs = []
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            row = json.loads(line)
            mc = row.get("main_clause") or {}
            mc_text = mc.get("text", "") if isinstance(mc, dict) else ""
            pairs.append(NativePair(
                positive=row["positive"],
                negative=row["negative"],
                predicate=row.get("predicate", ""),
                lang=row["lang"],
                domain=row.get("domain", ""),
                regime=row.get("regime", ""),
                expected_marker=row.get("expected_marker", ""),
                split=row.get("split", split),
                id=f"{lang}_{split}_{i:04d}",
                source_polarity=row.get("source_polarity", "positive"),
                flores_id=row.get("flores_id"),
                main_clause=mc_text,
            ))
    return pairs


def flatten_examples_for_conditions(examples: list[Example]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for ex in examples:
        rows.append(
            {
                "id": ex.id,
                "pair_type": ex.pair_type,
                "condition": "positive",
                "source_en": ex.positive,
                "expected_vi": ex.expected_positive_vi,
            }
        )
        rows.append(
            {
                "id": ex.id,
                "pair_type": ex.pair_type,
                "condition": "negative",
                "source_en": ex.negative,
                "expected_vi": ex.expected_negative_vi,
            }
        )
    return rows


def examples_to_jsonable(examples: list[Example]) -> list[dict[str, Any]]:
    return [asdict(ex) for ex in examples]
