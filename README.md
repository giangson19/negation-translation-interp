# "Not" Is Not Lost In Translation

Code and datasets for *"Not" Is Not Lost In Translation*.

## Setup

Use Python 3.10. Install the dependencies from this directory:

```bash
pip install -r requirements.txt
```

For Qwen3.5-9B, install `requirements-qwen3.5.txt` in a separate environment
instead. LLM evaluation requires `OPENAI_API_KEY`.

## Data

[Mini-minus-4](data/mini-minus-4/) contains 150 extraction pairs, 100
evaluation pairs, and 100 test pairs per language for EN/VI/FR/ZH. The
`extract` split is used to estimate directions and select SAE features;
`eval` is used to select intervention settings; `test` is held out.
RU/HI/AR/ID each have 100 test pairs.

[FLORES-minus-4](data/flores-minus-4/) contains naturalistic evaluation pairs
for EN/VI/FR/ZH. Directions and features are transferred from Mini-minus-4.

The translation settings are EN→VI and {VI,FR,ZH,RU,HI,AR,ID}→EN.
The commands below use Gemma-3-4B. Run them from this directory.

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

Outputs are saved under `outputs/activations/gemma-3-4b-it/`. Set `ACT_DIR`
to the timestamped directory printed by the script:

```bash
ACT_DIR=outputs/activations/gemma-3-4b-it/REPLACE_WITH_TIMESTAMP
```

`directions_<lang>.pt` contains the CAA directions;
`residuals_<lang>_<split>.pt` contains cached activations for probing and SAE
feature selection. The code names `main_verb` and `final_source_token`
correspond to negated predicate (NP) and final source token (FST) in the paper.

### Intervention evaluation

Both CAA and SAE interventions use $h'_t = h_t + \alpha d$: positive
$\alpha$ adds negation and negative $\alpha$ removes it. The CAA command
expresses the sign with `--mode add` or `--mode subtract` and takes
$|\alpha|$ through `--scales`; the SAE command takes signed coefficients
directly through `--scales`. On Mini-minus-4, interventions cover all
source-sentence tokens, excluding instructions and generated output.

Sweep layer-position pairs and $|\alpha| \in \{2,4,6\}$ on the EN evaluation
set, for both addition and removal:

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

Omitting `--layers` evaluates all layers in the direction file. Select one
layer-position pair on EN, then select addition and removal coefficients
on each language's evaluation set with that pair fixed. Evaluate the chosen
settings on `test`. For example, an EN addition run at L10/NP with $\alpha=2$ is:

```bash
python scripts/intervention_eval.py \
    --model google/gemma-3-4b-it --mode add \
    --directions "$ACT_DIR/directions_en.pt" \
    --lang en --target_lang vi --layers 10 --positions main_verb --scales 2 \
    --data_root data/mini-minus-4 --split test --n 100 \
    --source_region --device cuda:0 --output_root outputs
```

For cross-lingual intervention transfer among EN/VI/FR/ZH, use the direction
file from one language to intervene on another language's translation prompts.
For example, applying the EN direction to VI→EN translation uses
`directions_en.pt` with `--lang vi --target_lang en --dir_lang en`.
Repeat for each direction-language and evaluation-language pair, keeping the
selected layer and extraction position fixed.

## Causal intervention with sparse features

`dec_vec_weighted` constructs the SAE direction as
$\sum_f \delta_f W_{\mathrm{dec}}[f]$, where $\delta_f$ is the mean
negative-minus-positive feature activation at NP. It uses the same
intervention convention and source-token scope as CAA.

The EN-selected $K=1$ features and norm-matched coefficient magnitudes are:

| Model | Layer / feature | Feature file | $\lvert\alpha_{\mathrm{SAE}}\rvert$ |
|---|---|---|---|
| Gemma-3-4B | L4 / 331 | `configs/sae_k1_gemma-3-4b-it.json` | 14 |
| Qwen3.5-9B | L10 / 43677 | `configs/sae_k1_Qwen3.5-9B.json` | 11.70 |
| Llama-3.1-8B-Instruct | L13 / 12611 | `configs/sae_k1_Llama-3.1-8B-Instruct.json` | 32.71 |

Evaluate Gemma's fixed feature on the EN test set:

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

For transfer, change `--source_lang` and `--target_lang`, retaining
`--feature_lang en`, the feature file, and the coefficients. Discovery data
are still required to compute $\delta_f$ for fixed features.

To select the top-$K$ features by $\delta_f$, omit `--feature_ids_json` and
supply `--k_values`. Other layer/$K$ combinations require their own
norm-matched coefficients, calculated from the CAA and SAE direction norms
as described in the paper. The driver does not perform this calibration.

## Generalization

### Unseen languages

For RU/HI/AR/ID, retain the EN-derived CAA direction or EN-selected SAE feature
and its selected coefficient. Evaluate each language's Mini-minus-4 `test`
split with English as the translation target. For example, RU uses
`--lang ru --target_lang en --dir_lang en` in the CAA command, or
`--source_lang ru --target_lang en --feature_lang en` in the SAE command.
Keep `directions_en.pt` or the fixed EN feature file, respectively.

### Naturalistic sentences (FLORES-minus-4)

FLORES interventions cover only the main clause. `--position_ranges_json`
expects `{example_id: [start_token, end_token]}`, with an exclusive end,
in the full translation prompt. Range files must match the model, source
language, translation target, and source polarity. The range builder is not
yet included in this release.

With a range file for positive EN sources, CAA addition is:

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

SAE addition with the fixed EN feature is:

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

Run removal separately with ranges for negative sources: use `--mode subtract`
for CAA and `--scales -14` for this SAE feature. Each run accepts one range file.

The CAA command above evaluates flips with the LLM judge. For SAE, pass the
run's `details.jsonl` to the same judge after generation:

```bash
python scripts/rescore_intervention_llm.py \
    --results path/to/sae_run/details.jsonl \
    --lang en --target_lang vi \
    --data_root data/flores-minus-4 --split eval \
    --judge_model gpt-5.6-terra
```

The judge checks baseline polarity, intervention polarity, and meaning
preservation. Rescored results are written to `details_llm_v4.jsonl` and
`summaries_en_llm_v4.json` beside the input file.

## Gaussian direction control

Generate five Gaussian directions with the same norm as the CAA direction:

```bash
python scripts/ablations/build_gaussian_dirs.py \
    --activations_root "$ACT_DIR" \
    --lang en --layer 10 --position main_verb \
    --seed_base 0 --n_seeds 5 \
    --out_dir outputs/controls/gaussian/gemma-3-4b-it/L10
```

Replace `--directions` in the CAA evaluation command with each generated
`directions_en_gauss_seed0000.pt` through `0004`. Keep the layer, extraction
position, coefficient, intervention scope, and test set fixed. Report the
median flip rate across seeds for each addition/removal condition.

## Probing

Within-language probing and cross-lingual probe transfer use the cached
extraction and evaluation residuals:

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
