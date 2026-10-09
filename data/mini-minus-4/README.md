# Mini-minus-4

Companion to _"Not" Is Not Lost In Translation_. Synthetic
minimal-pair polarity dataset covering four source languages
(`en`, `vi`, `fr`, `zh`). Every row is a single-clause sentence in
`positive` polarity paired with its `negative` counterpart differing
only in the negation marker on the predicate. Three predicate-disjoint
splits per language: 150 `extract` (direction estimation), 100 `eval`
(pin selection / dev), 100 `test` (held-out headline reporting).

## Layout

```
mini-minus-4/
├── en/
│   ├── extract.jsonl   # 150 rows — direction estimation
│   ├── eval.jsonl      # 100 rows — pin selection / dev
│   └── test.jsonl      # 100 rows — held-out headline reporting
├── vi/  fr/  zh/       # same layout, 150 + 100 + 100 each
```

Splits are predicate-disjoint (350 unique predicates per language total).
All hyperparameters (per-model canonical pin: layer, position, α;
SAE K=1 feature; dose-response curves) are selected on `eval.jsonl`;
headline flip / preservation rates are reported on `test.jsonl` at the
frozen pins. The wider generator audit trail (`raw`, `overflow`,
`rejected`, `all_valid`) is not shipped — only the three released
splits are included.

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
| `split` | string | `"extract"`, `"eval"`, or `"test"` |

All three splits are disjoint by `generation_index` and
predicate-disjoint by construction. The `extract.jsonl` files here are
also the direction-estimation pool for FLORES-minus-4 experiments
(which ship no extract split of their own).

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

extract_en = load("extract", "en")     # 150 rows — direction estimation
eval_en    = load("eval",    "en")     # 100 rows — pin selection
test_en    = load("test",    "en")     # 100 rows — headline reporting

row = eval_en[0]
print(row["positive"])                 # source-polarity sentence
print(row["negative"])                 # negated counterpart
```

## Counts

| lang | extract | eval | test |
|---|---|---|---|
| en | 150 | 100 | 100 |
| vi | 150 | 100 | 100 |
| fr | 150 | 100 | 100 |
| zh | 150 | 100 | 100 |

## Unseen-language extension

Russian (`ru`), Hindi (`hi`), Arabic (`ar`), and Indonesian (`id`) each ship
100 held-out pairs in `<lang>/test.jsonl`. These are the existing
GPT-5.4-mini-generated, validator-verified test sets used for the paper's
unseen-source-language experiments. They have no extract or dev split.
Transfer the frozen EN direction or EN-selected SAE feature without
reselecting features or tuning scales on these languages; the target is EN.

| lang | extract | eval | test |
|---|---|---|---|
| ru | — | — | 100 |
| hi | — | — | 100 |
| ar | — | — | 100 |
| id | — | — | 100 |
