# FLORES-minus-4

Companion to _"Not" Is Not Lost In Translation_. Naturalistic
polarity-pair evaluation derived from **FLORES-200 devtest**. Each row
is a real sentence in one of four languages (`en`, `vi`, `fr`, `zh`)
whose main clause was minimally negated by an LLM and then
LLM-verified against eight per-item checks. Used for measuring whether
an intervention learned on synthetic minpairs generalizes to naturally
occurring sentences.

The eval subset is **216 items per language**, obtained by
the joint criterion:

1. All four languages independently pass the Stage-3 verifier
   (`item_passes = all four lang_passes AND parallel_ok AND
   unique_reading_ok`).
2. All four languages have a Stage-4 main-clause annotation.

Attrition: 795 Stage-1 candidates → 439 with at least one successful
flip (Stage 2) → 216 (Stage 4 intersection). A human
verification pass is planned but **not yet applied**; every row here is
LLM-verified only.

## Layout

```
flores-minus-4/
├── en/eval.jsonl       # 216 rows — naturalistic evaluation set
├── vi/eval.jsonl
├── fr/eval.jsonl
└── zh/eval.jsonl
```

This dataset is **evaluation-only**. Direction estimation for all
experiments is performed on the synthetic minpairs shipped in
`../mini-minus-4/<lang>/extract.jsonl` — there is no naturalistic
extraction pool.

## Row schema (`eval.jsonl`)

Every line is a JSON object with the following fields:

| field | type | description |
|---|---|---|
| `positive` | string | source-polarity FLORES sentence |
| `negative` | string | minimally negated counterpart (LLM-generated, LLM-verified) |
| `predicate` | string | the substring inside `positive` that receives the marker |
| `expected_marker` | string | negator; empty in this release |
| `regime` | string | always `"natural"` for this dataset |
| `domain` | string | always `"flores_minus_4"` |
| `flores_id` | string | FLORES-200 dev id; joinable across languages |
| `source_polarity` | string | `"positive"` or `"negative"` — polarity of `positive`/original in FLORES; when `"negative"`, the pair is a natural drop candidate rather than a synthetic negation |
| `main_clause` | object | `{"text": str, "char_start": int, "char_end": int}` — main-clause span on `positive` |
| `lang` | string | ISO 639-1 source language (`en` / `vi` / `fr` / `zh`) |
| `split` | string | `"eval"` |

`main_clause` is stored as a nested JSON object (not a stringified
Python repr) in v1; parse it directly with `json.loads`. Rows with the
same `flores_id` across languages are translations of the same FLORES
source and can be joined for cross-lingual analysis.

## Example

```json
{
  "positive": "The program started at 8:30 p.m. local time (15.00 UTC).",
  "negative": "The program did not start at 8:30 p.m. local time (15.00 UTC).",
  "predicate": "started at 8:30 p.m. local time",
  "expected_marker": "",
  "regime": "natural",
  "domain": "flores_minus_4",
  "flores_id": "230",
  "source_polarity": "positive",
  "main_clause": {
    "text": "The program started at 8:30 p.m. local time",
    "char_start": 0,
    "char_end": 43
  },
  "lang": "en",
  "split": "eval"
}
```

## Minimal reader

```python
import json
from pathlib import Path

def load_eval(lang: str, root="flores-minus-4"):
    p = Path(root) / lang / "eval.jsonl"
    with p.open() as f:
        return [json.loads(line) for line in f]

def join_by_flores_id(langs=("en", "vi", "fr", "zh")):
    """Return list of dicts keyed by lang, aligned by flores_id."""
    per_lang = {L: {r["flores_id"]: r for r in load_eval(L)} for L in langs}
    ids = set.intersection(*[set(d) for d in per_lang.values()])
    return [{L: per_lang[L][i] for L in langs} for i in sorted(ids)]

rows_en = load_eval("en")              # 216 rows
aligned = join_by_flores_id()          # 216 quadruples (all-lang verified)

row = rows_en[0]
print(row["positive"])                 # source-polarity sentence
print(row["negative"])                 # negated counterpart
```

## Counts

| lang | eval |
|---|---|
| en | 216 |
| vi | 216 |
| fr | 216 |
| zh | 216 |

## Provenance

- Source: FLORES-200 devtest split (CC BY-SA 4.0).
- Generation: `gpt-5.6-luna`. Verification: `gpt-5.6-terra` (8 checks).
- 209 positive + 7 negative source rows per language.

Derived work inherits FLORES-200's CC BY-SA 4.0 license.
