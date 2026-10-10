# "Not" Is Not Lost In Translation

Code and datasets for *"Not" Is Not Lost In Translation*.

## Setup

With Python 3.10, install dependencies with:

```bash
pip install -r requirements.txt
```

For Qwen3.5-9B, install `requirements-qwen3.5.txt` in a separate environment
instead. LLM evaluation requires `OPENAI_API_KEY`.

Examples below use Gemma-3-4B. Run them from this directory and change the
model and arguments as needed.

## Data

[Mini-minus-4](data/README.md#mini-minus-4) contains 150 extraction pairs, 100
evaluation pairs, and 100 test pairs per language for EN/VI/FR/ZH. The
`extract` split is used to estimate directions and select SAE features;
`eval` is used to select intervention settings; `test` is held out.
RU/HI/AR/ID each have 100 test pairs.

[FLORES-minus-4](data/README.md#flores-minus-4) contains naturalistic evaluation pairs
for EN/VI/FR/ZH. Directions and features are transferred from Mini-minus-4.

The translation settings are EN→VI and VI/FR/ZH/RU/HI/AR/ID→EN.

## Contrastive Activation Addition (CAA)

### Direction extraction

Extract residual-stream activations and compute the mean negative-minus-positive
direction at each layer and position:

```bash
python scripts/collect_activations.py \
    --model google/gemma-3-4b-it \
    --data_root data/mini-minus-4 \
    --langs en vi fr zh --splits extract eval \
    --layer_start_frac 0.10 --layer_end_frac 0.55 \
    --dtype bfloat16 --device cuda:0 --output_root outputs
```

Set `ACT_DIR` to the output directory printed by the script:

```bash
ACT_DIR=outputs/activations/gemma-3-4b-it/REPLACE_WITH_TIMESTAMP
```

`directions_<lang>.pt` stores CAA directions; `residuals_<lang>_<split>.pt`
stores activations. `main_verb` = negated predicate (NP);
`final_source_token` = final source token (FST).

### Intervention evaluation

Both methods modify activations as $h'_t = h_t + \alpha d$. Positive
$\alpha$ adds negation; negative $\alpha$ removes it. CAA uses `--mode` for
the sign and `--scales` for $|\alpha|$; SAE takes signed values through
`--scales`. On Mini-minus-4, interventions apply to source tokens only.

Example EN evaluation sweep:

```bash
for mode in add subtract; do
    python scripts/intervention_eval.py \
        --model google/gemma-3-4b-it --mode "$mode" \
        --directions "$ACT_DIR/directions_en.pt" \
        --lang en --target_lang vi \
        --positions main_verb final_source_token --scales 2 4 6 \
        --data_root data/mini-minus-4 --split eval --n 100 \
        --source_region --device cuda:0 --output_root outputs
done
```

## Causal intervention with sparse features

`dec_vec_weighted` constructs the SAE direction as
$\sum_f \delta_f W_{\mathrm{dec}}[f]$, where $\delta_f$ is the mean
negative-minus-positive feature activation at NP.

EN-selected $K=1$ features and norm-matched coefficients:

| Model | Layer / feature | Feature file | $\lvert\alpha_{\mathrm{SAE}}\rvert$ |
|---|---|---|---|
| Gemma-3-4B | L4 / 331 | `configs/sae_k1_gemma-3-4b-it.json` | 14 |
| Qwen3.5-9B | L10 / 43677 | `configs/sae_k1_Qwen3.5-9B.json` | 11.70 |
| Llama-3.1-8B-Instruct | L13 / 12611 | `configs/sae_k1_Llama-3.1-8B-Instruct.json` | 32.71 |

Example command using Gemma's EN-selected feature on the EN test set:

```bash
python scripts/sae_intervention_eval.py \
    --model google/gemma-3-4b-it --widths 16k --l0 big \
    --layers 4 --feature_ids_json configs/sae_k1_gemma-3-4b-it.json \
    --selection dim --selection_position main_verb \
    --intervention dec_vec_weighted --scales -14 14 --scopes source_region \
    --feature_lang en --source_lang en --target_lang vi \
    --discovery_data_root data/mini-minus-4 --n_discovery 150 \
    --residual_cache "$ACT_DIR" \
    --data_root data/mini-minus-4 --split test --n_eval 100 \
    --device cuda:0 --output_root outputs
```

For example, set `--feature_lang en` to use the EN-selected feature on another
source language. Set `--source_lang` and `--target_lang` for the translation
direction. The discovery set supplies $\delta_f$, including for fixed features.

For top-$K$ selection by $\delta_f$, replace `--feature_ids_json` with
`--k_values`. Supply norm-matched coefficients for each layer/$K$ combination;
the driver does not calculate them.

## Generalization

### Unseen languages

RU/HI/AR/ID are evaluated with English as the target. For example, RU uses
`--lang ru --target_lang en --dir_lang en` in the CAA command, or
`--source_lang ru --target_lang en --feature_lang en` in the SAE command.

### Naturalistic sentences (FLORES-minus-4)

Example CAA addition command for EN→VI:

```bash
python scripts/intervention_eval.py \
    --model google/gemma-3-4b-it --mode add \
    --directions "$ACT_DIR/directions_en.pt" \
    --lang en --target_lang vi --dir_lang en \
    --layers 10 --positions main_verb --scales 2 \
    --data_root data/flores-minus-4 --split eval --n 216 \
    --position_ranges_json path/to/gemma_en_vi_positive_ranges.json \
    --use_llm_judge --judge_model gpt-5.6-terra \
    --device cuda:0 --output_root outputs
```

Example SAE addition command for EN→VI:

```bash
python scripts/sae_intervention_eval.py \
    --model google/gemma-3-4b-it --widths 16k --l0 big \
    --layers 4 --feature_ids_json configs/sae_k1_gemma-3-4b-it.json \
    --selection dim --selection_position main_verb \
    --intervention dec_vec_weighted --scales 14 --scopes clause_only \
    --position_ranges_json path/to/gemma_en_vi_positive_ranges.json \
    --feature_lang en --source_lang en --target_lang vi \
    --discovery_data_root data/mini-minus-4 --n_discovery 150 \
    --residual_cache "$ACT_DIR" \
    --data_root data/flores-minus-4 --split eval --n_eval 216 \
    --device cuda:0 --output_root outputs
```


## Random direction control

Example command to generate five random directions matched to the CAA norm:

```bash
python scripts/ablations/build_gaussian_dirs.py \
    --activations_root "$ACT_DIR" \
    --lang en --layer 10 --position main_verb \
    --seed_base 0 --n_seeds 5 \
    --out_dir outputs/controls/gaussian/gemma-3-4b-it/L10
```

Use the generated `directions_en_gauss_seed0000.pt` to `0004` as the
`--directions` input to `intervention_eval.py`.

## Probing

Example probing commands:

```bash
python scripts/probing.py within \
    --residuals_dir "$ACT_DIR" --directions_dir "$ACT_DIR" \
    --langs en vi fr zh --positions main_verb final_source_token \
    --output_root outputs

python scripts/probing.py pairwise \
    --residuals_dir "$ACT_DIR" --model_name gemma-3-4b-it \
    --langs en vi fr zh --positions main_verb final_source_token \
    --output_root outputs
```

## Translation-quality baseline

Evaluate unmodified translations with chrF, COMET-Kiwi, and LLM-judged
polarity preservation:

```bash
python scripts/flores_mt_benchmark.py \
    --dataset data/flores-minus-4 --model google/gemma-3-4b-it \
    --source_langs en --target_langs vi,fr,zh --polarity both \
    --max_new_tokens 128 --judge_model gpt-5.6-luna \
    --device cuda:0 --out outputs/flores_mt/gemma-3-4b-it.jsonl
```
