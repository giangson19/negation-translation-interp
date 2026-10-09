# Negation translation datasets

Companion data release for the paper **_"Not" Is Not Lost In
Translation_**. Two polarity-pair datasets covering the same four
source languages (`en`, `vi`, `fr`, `zh`), organised as JSON Lines
files split by language and by role (`extract` for direction
estimation, `eval` for evaluation).

| Dataset | Construction | Row count (per language) | Purpose |
|---|---|---|---|
| [Mini-minus-4](mini-minus-4/) | synthetic minpairs (LLM-generated, template-controlled) | 150 extract + 100 eval + 100 test | Direction estimation + pin selection + held-out headline reporting |
| [FLORES-minus-4](flores-minus-4/) | naturalistic FLORES-200 sentences (LLM-negated, human-verified) | 216 eval | Generalization test — does a direction learned on minpairs transfer to real sentences? |

Direction estimation for every experiment is performed on the
**Mini-minus-4 `extract.jsonl`** files. FLORES-minus-4 is
evaluation-only — there is no naturalistic extraction pool.

## Directory layout

```
./
├── README.md                       # this file
├── mini-minus-4/
│   ├── README.md                   # schema + reader for the synthetic dataset
│   ├── en/{extract,eval,test}.jsonl
│   ├── vi/{extract,eval,test}.jsonl
│   ├── fr/{extract,eval,test}.jsonl
│   └── zh/{extract,eval,test}.jsonl
└── flores-minus-4/
    ├── README.md                   # schema + reader for the naturalistic dataset
    ├── en/eval.jsonl
    ├── vi/eval.jsonl
    ├── fr/eval.jsonl
    └── zh/eval.jsonl
```

## Schema at a glance

Every row in every file carries the core polarity-pair fields:
`positive`, `negative`, `predicate`, `lang`, `split`. The two datasets
diverge on regime-specific fields — see the per-dataset READMEs for
the full tables:

| field | Mini-minus-4 | FLORES-minus-4 |
|---|---|---|
| `positive`, `negative`, `predicate`, `lang`, `split` | ✓ | ✓ |
| `expected_marker` | negator inserted by template (`"not"`, `"không"`, …) | — |
| `neg_type` | `"sentential"` | — |
| `regime` | `"be_modal"`, `"have_do"`, … | `"natural"` |
| `domain` | topical (`"animals"`, …) | `"flores_minus_4"` |
| `gen_model`, `generation_index` | generator tag and row id | — |
| `flores_id` | — | FLORES-200 devtest id, joinable across languages |
| `source_polarity` | — | `"positive"` / `"negative"` |
| `main_clause` | — | `{"text","char_start","char_end"}` |

## Minimal reader

Both files are UTF-8 JSON Lines:

```python
import json
from pathlib import Path

def load(dataset: str, split: str, lang: str,
         root=".") -> list[dict]:
    p = Path(root) / dataset / lang / f"{split}.jsonl"
    with p.open() as f:
        return [json.loads(line) for line in f]

mini_extract = load("mini-minus-4",   "extract", "en")   # 150 rows
mini_eval    = load("mini-minus-4",   "eval",    "en")   # 100 rows
mini_test    = load("mini-minus-4",   "test",    "en")   # 100 rows
flores_eval  = load("flores-minus-4", "eval",    "en")   # 216 rows
```

## Examples

Mini-minus-4 (`mini-minus-4/en/eval.jsonl`):

```json
{"positive": "The parrot can talk.", "negative": "The parrot can not talk.", "predicate": "talk", "lang": "en", "neg_type": "sentential", "regime": "be_modal", "expected_marker": "not", "domain": "animals", "generation_index": 210, "gen_model": "gpt-5.4-mini", "split": "eval"}
```

FLORES-minus-4 (`flores-minus-4/en/eval.jsonl`):

```json
{"positive": "The program started at 8:30 p.m. local time (15.00 UTC).", "negative": "The program did not start at 8:30 p.m. local time (15.00 UTC).", "predicate": "started at 8:30 p.m. local time", "lang": "en", "domain": "flores_minus_4", "regime": "natural", "expected_marker": "", "split": "eval", "flores_id": 230, "source_polarity": "positive", "main_clause": {"text": "The program started at 8:30 p.m. local time", "char_start": 0, "char_end": 43}}
```

## Row counts

| lang | mini extract | mini eval | mini test | flores eval |
|---|---|---|---|---|
| en | 150 | 100 | 100 | 216 |
| vi | 150 | 100 | 100 | 216 |
| fr | 150 | 100 | 100 | 216 |
| zh | 150 | 100 | 100 | 216 |

## Licensing

- **Mini-minus-4**: generated with `gpt-5.4-mini`, released under Apache-2.0.
- **FLORES-minus-4**: derived from FLORES-200 (dev split); the negated
  counterparts are LLM-generated and human-verified. Derived work
  inherits FLORES-200's **CC BY-SA 4.0** license.

## Unseen source languages

`mini-minus-4/{ru,hi,ar,id}/test.jsonl` contains 100 pairs per language.
These test-only extensions evaluate transfer of EN-derived directions and
features to Russian, Hindi, Arabic, and Indonesian, with EN as the target.
Use `--split test` and retain EN as the direction/feature discovery language.
