# "Not" Is Not Lost In Translation

Reproduction recipe for the mechanistic experiments in *"Not" Is Not Lost In
Translation*.

## Layout

```
.
├── data/
│   ├── mini-minus-4/          # synthetic minimal pairs (en/vi/fr/zh, extract+eval+test splits)
│   └── flores-minus-4/        # naturalistic canonical eval set (en/vi/fr/zh, eval only)
├── negation/                  # core library (positions, hooks, criteria, judge, SAE utils)
└── scripts/
    ├── collect_activations.py         # Step 0: residuals + diff-in-means directions
    ├── probing.py
    ├── intervention_eval.py           # dense CAA steering
    ├── sae_intervention_eval.py       # SAE feature selection + steering
    ├── flores_mt_benchmark.py         # translation-quality baseline
    ├── rescore_intervention_llm.py    # post-hoc LLM-judge rescoring
    └── ablations/
        └── build_gaussian_dirs.py
```

All commands below are run from the repo root. Set `OPENAI_API_KEY` in the
environment before any command that uses the LLM judge. GPU commands assume
`cuda:0`; override with `--device cuda:N`.

## Environments

- `requirements.txt` — base env (Gemma, Llama, Qwen3-4B).
- `requirements-qwen3.5.txt` — separate env with a newer `transformers`
  needed for the Qwen3.5-9B architecture. Use it only for runs that load a
  `Qwen/Qwen3.5-*` checkpoint.

## Step 0 — Collect activations

Extract per-lang residual streams and diff-in-means directions. Every
downstream experiment consumes this cache.

```bash
python scripts/collect_activations.py \
    --model google/gemma-3-4b-it \
    --data_root data/mini-minus-4 \
    --langs en vi fr zh --splits extract eval \
    --device cuda:0
```

Outputs land under `outputs/activations/<model_tag>/<timestamp>/`.

## Probing

Linear probe on residual streams: within-language accuracy plus 4×4
cross-lingual transfer.

```bash
python scripts/probing.py \
    --act_dir outputs/activations/gemma-3-4b-it/<timestamp> \
    --langs en vi fr zh
```

## CAA Steering (dense)

Additive steering along the diff-in-means direction, evaluated per-layer /
per-position on the Mini-minus-4 set.

```bash
python scripts/intervention_eval.py \
    --mode add --model google/gemma-3-4b-it \
    --directions outputs/activations/gemma-3-4b-it/<timestamp>/directions_en.pt \
    --lang en --layers 10 --positions main_verb --scales 2 \
    --data_root data/mini-minus-4 --source_region \
    --device cuda:0
```

Naturalistic FLORES-minus-4 evaluation with LLM judge auto-enabled:

```bash
python scripts/intervention_eval.py \
    --mode add --model google/gemma-3-4b-it \
    --directions outputs/activations/gemma-3-4b-it/<timestamp>/directions_en.pt \
    --lang en --layers 10 --positions main_verb --scales 2 \
    --data_root data/flores-minus-4 --source_region --n 216
```

Removal (negation → positive) with `--mode subtract`.

## SAE (Selection + Steering)

Diff-in-means feature selection over Gemma Scope SAEs, followed by
decoder-vector steering.

```bash
python scripts/sae_intervention_eval.py \
    --model google/gemma-3-4b-it \
    --widths 16k --l0 big \
    --residual_cache outputs/activations/gemma-3-4b-it/<timestamp> \
    --layers 4 7 10 \
    --k_values 1 2 5 10 \
    --selection dim --selection_position main_verb \
    --intervention dec_vec_weighted \
    --scales 2 4 8 --scopes source_region \
    --data_root data/mini-minus-4 \
    --device cuda:0
```

For FLORES-minus-4, use `--data_root data/flores-minus-4 --split eval
--n_eval 216 --discovery_data_root data/mini-minus-4 --feature_lang en`.
The main-repo FLORES directory carries copies of Mini extraction files;
this release keeps those files only under Mini and names discovery separately.
Discovery uses Mini's extraction pairs even with fixed feature IDs, because
their signed DIM weights must be computed. `--residual_cache` must contain
residuals for that same discovery set and feature language. The SAE driver
generates and rule-scores outputs; pass its `details.jsonl` to
`rescore_intervention_llm.py` for the FLORES headline metric.

Held-out Mini runs require `--split test` in both intervention drivers.
RU/HI/AR/ID each contain 100 test pairs and no discovery splits. For dense
transfer, use `--lang ru --dir_lang en --split test` with the EN direction
file (likewise for `hi`, `ar`, `id`). For SAE transfer, use `--source_lang ru
--feature_lang en --split test` with the frozen EN feature and scale. These
four source languages translate into English by default.

## Translation-quality baseline

Un-intervened MT with chrF, COMET-Kiwi, and LLM-judged polarity preservation.

```bash
python scripts/flores_mt_benchmark.py \
    --dataset data/flores-minus-4 \
    --model google/gemma-3-4b-it \
    --source_langs en --target_langs vi,fr,zh \
    --out outputs/flores_mt/gemma-3-4b-it.jsonl \
    --device cuda:0
```

## LLM-judge rescoring

Intervention judging defaults to GPT-5.6-Terra; baseline MT preservation uses
GPT-5.6-Luna. Override either with `--judge_model`. Prompt B asks for A/B
main-clause polarity and meaning preservation, with no collateral condition.
The revised prompt has a separate cache key. Offline rescoring writes
`<stem>_llm_v4.jsonl` and `summaries_<lang>_llm_v4.json`, preserving older
outputs. Resume distinguishes layers, directions, scopes, input text,
prompt version, and judge model.

Any intervention run produced with `--no_llm_judge` (or from a legacy sweep)
can be rescored offline with Prompt B:

```bash
python scripts/rescore_intervention_llm.py \
    --results outputs/intervention_eval/add/<run_dir>/results_vi.jsonl \
    --lang vi --target_lang en \
    --data_root data/flores-minus-4
```

## Ablations


**Norm-matched Gaussian direction control (CPU):**

```bash
python scripts/ablations/build_gaussian_dirs.py \
    --activations_root outputs/activations/gemma-3-4b-it/<timestamp> \
    --lang en --layer 10 --position main_verb \
    --seed_base 0 --n_seeds 5 \
    --out_dir outputs/controls/gaussian/gemma-3-4b-it/L10
```

Pass each generated `directions_en_gauss_seed0000.pt` (through `0004`) to
`intervention_eval.py --directions`, using the same layer, extraction
position, source-region scope, split, and per-language/per-mode scale as
the real-direction run. Evaluate both `--mode add` and `--mode subtract`;
report the median flip rate across five seeds for each cell. The manifest
records seeds, reference norm, and cosine to the real direction. Default
seeds are 0–4, as specified in the paper.

## Notes

- `main_verb` in code = "negated predicate" (np) in the paper;
  `final_source_token` = "fst".
- `Mini-minus-4` (synthetic, three splits: `extract` / `eval` / `test`) and
  `FLORES-minus-4` (naturalistic, `eval` only) are the two released
  evaluation datasets. See `data/mini-minus-4/README.md` for the
  dev/held-out split policy.
- Intervention output directory: `outputs/intervention_eval/<mode>/<run>/`;
  SAE runs land under `outputs/sae_intervention_eval/<run>/`.
