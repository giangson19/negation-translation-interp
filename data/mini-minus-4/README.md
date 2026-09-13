# Mini-minus-4

Companion to _"Not" Is Not Lost In Translation_. Synthetic
minimal-pair polarity dataset covering four source languages
(`en`, `vi`, `fr`, `zh`). Every row is a single-clause sentence in
`positive` polarity paired with its `negative` counterpart differing
only in the negation marker on the predicate. Used both for
diff-in-means direction extraction (150 rows/lang) and for canonical
CAA/SAE steering evaluation (100 rows/lang).

## Layout

```
mini-minus-4/
├── en/
│   ├── extract.jsonl   # 150 rows — direction estimation
│   └── eval.jsonl      # 100 rows — steering evaluation
├── vi/  fr/  zh/       # same layout, 100 eval + 150 extract each
```

The wider generator audit trail (`raw`, `overflow`, `rejected`,
`all_valid`) is not shipped with the release; only the two splits used
in the paper are included.

## Row schema (JSON Lines, UTF-8)

Every line is a JSON object with the following fields:

| field | type | description |
|---|---|---|
| `positive` | string | source-polarity sentence (single clause) |
| `negative` | string | negated counterpart (same clause, one marker flipped) |
| `predicate` | string | the substring inside `positive` that receives the marker |
| `expected_marker` | string | canonical negator inserted to form `negative` (e.g. `"not"`, `"không"`, `"pas"`, `"不"`) |
| `neg_type` | string | negation type, always `"sentential"` in v1 |
| `regime` | string | generation regime label — one of `"be_modal"`, `"have_do"`, `"verb"`, … |
| `domain` | string | topical domain of the pair (e.g. `"animals"`, `"transportation"`) |
| `generation_index` | string | generator-side row id; unique within `(lang, split)` |
| `gen_model` | string | generator model tag (`"gpt-5.4-mini"` in v1) |
| `lang` | string | ISO 639-1 source language (`en` / `vi` / `fr` / `zh`) |
| `split` | string | `"extract"` or `"eval"` |

Extract and eval splits are disjoint by `generation_index`. The
`extract.jsonl` files here are also the direction-estimation pool for
FLORES-minus-4 experiments (which ship no extract split of their own).

## Example

```json
{
  "positive": "The parrot can talk.",
  "negative": "The parrot can not talk.",
  "predicate": "talk",
  "expected_marker": "not",
  "neg_type": "sentential",
  "regime": "be_modal",
  "domain": "animals",
  "generation_index": "210",
  "gen_model": "gpt-5.4-mini",
  "lang": "en",
  "split": "eval"
}
```

## Minimal reader

```python
import json
from pathlib import Path

def load(split: str, lang: str, root="mini-minus-4"):
    p = Path(root) / lang / f"{split}.jsonl"
    with p.open() as f:
        return [json.loads(line) for line in f]

eval_en = load("eval", "en")           # 100 rows
extract_en = load("extract", "en")     # 150 rows

row = eval_en[0]
print(row["positive"])                 # source-polarity sentence
print(row["negative"])                 # negated counterpart
```

## Counts

| lang | extract | eval |
|---|---|---|
| en | 150 | 100 |
| vi | 150 | 100 |
| fr | 150 | 100 |
| zh | 150 | 100 |
