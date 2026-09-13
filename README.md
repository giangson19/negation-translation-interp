# "Not" Is Not Lost In Translation

Reproduction recipe for the mechanistic experiments in *"Not" Is Not Lost In
Translation*.

## Layout

```
.
├── data/
│   ├── mini-minus-4/          # synthetic minimal pairs (en/vi/fr/zh, extract+eval splits)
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
        └── build_baseline_directions.py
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

The same script drives the FLORES-minus-4 sweep by switching `--data_root`
to `data/flores-minus-4`.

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

Any intervention run produced with `--no_llm_judge` (or from a legacy sweep)
can be rescored offline with Prompt B:

```bash
python scripts/rescore_intervention_llm.py \
    --results outputs/intervention_eval/add/<run_dir>/results_vi.jsonl \
    --lang vi --target_lang vi \
    --data_root data/flores-minus-4
```

## Ablations


**v_not unembedding control:**

```bash
python scripts/ablations/build_v_not_control.py \
    --model google/gemma-3-4b-it --layer 10 \
    --dir_pt_dir outputs/activations/gemma-3-4b-it/<timestamp>
```

Then feed the produced `directions_notavg_L<layer>.pt` into
`intervention_eval.py --directions`.

## Notes

- `main_verb` in code = "negated predicate" (np) in the paper;
  `final_source_token` = "fst".
- `Mini-minus-4` (synthetic) and `FLORES-minus-4` (naturalistic) are the two
  released evaluation datasets; both share the per-lang `eval.jsonl` schema
  under `data/`.
- Intervention output directory: `outputs/intervention_eval/<mode>/<run>/`;
  SAE runs land under `outputs/sae_intervention_eval/<run>/`.
