# Cross-model activation mapping study

This repository contains the reports, frozen outputs, historical scripts, and next-run harness for an exploratory Qwen3 donor-to-recipient activation-mapping study.

## Research question

Can a hidden-state map from Qwen3-8B-Base predict a useful edit for Qwen3-1.7B-Base, beyond a shared average edit, on country-recall prompts?

The goal is correct recipient answers. A map-specific result also has to beat same-size mean and shuffled controls; accuracy gains from a shared direction alone do not show that the donor-conditioned map helped.

## Current evidence

The initial 64-site cohort favored the paired map by four net answers over the best controls. Its 23-subject replication did not: the mean and one shuffle each scored one more net answer than the paired map. On 96 independent UNESCO sites, the paired map gained eight net answers over clean 1.7B, while a donor-sized mean edit gained the same eight. Paired and donor-sized mean edits differed on four sites, with two wins each.

The latest result supports testing an edit. It does not establish that the fitted donor-conditioned component improves over the average direction. The audit and proposed estimator experiment are in [`reports/2026-12-10-map-fit-audit.md`](reports/2026-12-10-map-fit-audit.md).

## Repository layout

- `reports/` contains the audit, experimental decision, and scope limits.
- `results/` contains the three raw JSON Lines reports behind the latest conclusions.
- `harness/` contains the next-run estimator comparison, its historical script dependency closure and manifests, and a hash-verifying fetcher for the LRE fact files.

Model checkpoints and activation-cache tensors are not included. The harness expects the pinned Hugging Face snapshots and the earlier frozen activation captures to be available locally on a CUDA machine.

## Run the proposed experiment

The entry point is `harness/test_lre_residual_map_estimators.py`. It uses the adjacent historical helper modules and frozen inputs. Run from this directory with Python 3.12, PyTorch, Transformers, `safetensors`, and the cached Qwen3 model snapshots:

```bash
python harness/test_lre_residual_map_estimators.py \
  --cache-dir /path/to/local/platos_key_capped_fit_captures \
  --output results/lre_residual_map_estimators.jsonl
```

First fetch and verify the LRE source files:

```bash
python harness/fetch_lre_data.py
```

The script refuses to overwrite an output. It uses the previously reported 96-site UNESCO cohort for development, chooses the estimator there, and evaluates the frozen choice on a second deterministic 96-site cohort with disjoint site IDs and subjects. The cohorts can contain the same countries, so this is not a country-disjoint generalization test. The helper modules are copied unchanged from the local experiment harness because they verify frozen report and source hashes; the dependency closure is larger than the new experiment itself. Data terms and attribution are in [`DATA_SOURCES.md`](DATA_SOURCES.md).

This is an experiment harness, not a completed run. No GPU run is represented as having occurred in this repository.

## Provenance

- Models: Qwen3-8B-Base revision `49e3418fbbbca6ecbdf9608b4d22e5a407081db4`; Qwen3-1.7B-Base revision `ea980cb0a6c2ae4b936e82123acc929f1cec04c1`.
- LRE Relations data revision: `1b9ec3cf2b8368e42bde7e80fcef384312a6ec07`.
- UNESCO snapshot SHA-256: `75a318ffbcde03ed5298d389e08e4cee92abd3a0c632bf3f60e695ab15ca1842`.
- Prior 96-site donor-contribution report SHA-256: `095eb41270abfbcb8373460884462e158c545ea174fd6f4d0b96739b5693d019`.

The scripts are preserved as executed. For method context, see the Hazy Research [Plato’s Key paper](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key), the [LRE project](https://lre.baulab.info/), and the [UNESCO World Heritage dataset](https://data.unesco.org/explore/dataset/whc001/).
