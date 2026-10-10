# Datasets

| Dataset | Source languages | Pairs per language |
|---|---|---|
| Mini-minus-4 | EN/VI/FR/ZH | 150 extraction, 100 evaluation, 100 test |
| Mini-minus-4 unseen languages | RU/HI/AR/ID | 100 test |
| FLORES-minus-4 | EN/VI/FR/ZH | 216 evaluation |

UTF-8 JSON Lines, one sentence pair per row:

```text
mini-minus-4/{en,vi,fr,zh}/{extract,eval,test}.jsonl
mini-minus-4/{ru,hi,ar,id}/test.jsonl
flores-minus-4/{en,vi,fr,zh}/eval.jsonl
```

## Shared fields

| Field | Type | Description |
|---|---|---|
| `positive` | string | Positive sentence |
| `negative` | string | Negative counterpart |
| `predicate` | string | Predicate annotation for the pair |
| `lang` | string | Lowercase source language code |
| `split` | string | `extract`, `eval`, or `test` |

## Mini-minus-4

Synthetic minimal pairs generated with GPT-5.4-mini. Positive and negative
sentences share lexical content and structure apart from polarity.

`extract`: CAA direction estimation and SAE feature selection;
`eval`: intervention setting selection; `test`: held-out evaluation.
Predicates do not overlap across splits.

| Field | Type | Description |
|---|---|---|
| `expected_marker` | string | Negation marker used in the negative sentence |
| `neg_type` | string | `sentential` |
| `regime` | string | Predicate construction, such as `be_modal`, `have_do`, or `verb` |
| `domain` | string | Topic of the sentence pair |
| `generation_index` | integer | Index assigned during generation |
| `gen_model` | string | `gpt-5.4-mini` |

Example from `mini-minus-4/en/eval.jsonl`:

```json
{
  "positive": "The parrot can talk.",
  "negative": "The parrot can not talk.",
  "predicate": "talk",
  "lang": "en",
  "neg_type": "sentential",
  "regime": "be_modal",
  "expected_marker": "not",
  "domain": "animals",
  "generation_index": 210,
  "gen_model": "gpt-5.4-mini",
  "split": "eval"
}
```

## FLORES-minus-4

Naturalistic polarity pairs derived from FLORES-200 devtest. GPT-5.6-Luna
selects candidate sentences and generates polarity-flipped counterparts;
GPT-5.6-Terra verifies grammaticality, polarity reversal, and meaning
preservation apart from polarity.

Pairs are aligned across languages by `flores_id`. Each language has 209
positive originals and seven negative originals, all in `eval.jsonl`.

| Field | Type | Description |
|---|---|---|
| `expected_marker` | string | Source negation marker when recorded; otherwise empty |
| `regime` | string | `natural` |
| `domain` | string | `flores_minus_4` |
| `flores_id` | integer | FLORES-200 devtest ID shared across languages |
| `source_polarity` | string | Polarity of the original FLORES sentence: `positive` or `negative` |
| `main_clause` | object | Clause text and character offsets in `positive` |

`main_clause` contains `text`, `char_start`, and `char_end`, with an exclusive
end.

Example from `flores-minus-4/en/eval.jsonl`:

```json
{
  "positive": "He built a WiFi door bell, he said.",
  "negative": "He did not build a WiFi door bell, he said.",
  "predicate": "built a WiFi door bell",
  "lang": "en",
  "domain": "flores_minus_4",
  "regime": "natural",
  "expected_marker": "",
  "split": "eval",
  "flores_id": 6,
  "source_polarity": "positive",
  "main_clause": {
    "text": "He built a WiFi door bell",
    "char_start": 0,
    "char_end": 24
  }
}
```

## Reading the data

From the repository root:

```python
import json
from pathlib import Path

path = Path("data/mini-minus-4/en/extract.jsonl")
with path.open(encoding="utf-8") as f:
    pairs = [json.loads(line) for line in f]
```
