# PAIRS joint amortized inference for HH -> bb tautau

Joint amortized Bayesian inference over the di-Higgs signal strength mu_HH and the Higgs self-coupling modifier kappa_lambda from HH -> bb tautau events, using the **PAIRS** framework (*Pretraining Aggregators for Inference at aRbitrary Set-sizes*, [arXiv:2605.07972](https://arxiv.org/abs/2605.07972)) in PyTorch. Optional set-level nuisances (process rates, JES/TES/JER) are supported.

Each script and module documents itself: run `uv run python <script> --help` or read the docstring at the top of the file. This README only gives the overview.

## Pipeline

The posterior p(mu_HH, kappa_lambda | X_N) for a dataset of N selected events is learned in three stages, so that no gradient step ever touches a full dataset:

1. **Stage 1:** train a per-event embedder t_omega(x) in R^l and a conditional flow head jointly on tiny sets (N in {1, M}, mean-pooled). By Theorem 1 of the paper this yields a sufficient statistic for arbitrary N.
2. **Stage 2:** freeze t_omega, embed every MC event once and cache Poisson-drawn pseudo-datasets as (theta, mean embedding, N).
3. **Stage 3:** train the dataset-level flow head q(theta | mean embedding, N) on the cached aggregates (milliseconds per step).

## Setup

```bash
cd inference
uv sync                  # once; installs the locked environment
uv run pytest -q         # unit and smoke tests (see TEST_SUMMARY.md)
```

Inputs are `HH.csv top.csv DYbb.csv ZH.csv higgs.csv` (+ `.csv.meta`) from `../rivet/`, read from `inference/` by default (`--data-dir`). They are git-ignored. The selected-event `.npz` cache in `inference/cache/` is not invalidated when a CSV changes; delete it after regenerating inputs.

## Production command

```bash
# Settled production run (norm nuisances, l=256, Stage 1 mu<=150 + NominalClassifier IS, 95% N=2, ~25 min Stage 1)
uv run python run_pipeline.py --stage all \
  --nuisances norm --k-factor 3.0 --embed-dim 256 \
  --no-stage1-iw --stage1-mu-max 150 --stage1-clf-is \
  --stage1-n2-frac 0.95 --stage1-epochs 60 --stage1-batches 200 --stage1-patience 25 \
  --stage2-mc-bootstrap --device mps \
  --output-dir outputs/norm_k3_l256_mu150_clf_is_n2_95
```

The defaults of `run_pipeline.py` are not representative of this setting (see [`../FINDINGSSUMMARY.md`](../FINDINGSSUMMARY.md)).

## Scripts

| Script | Purpose | Details |
| :--- | :--- | :--- |
| `run_pipeline.py` | Train and evaluate PAIRS (`--stage {all,prepare,stage1,stage2,stage3,eval}`) | module docstring / `--help` |
| `run_benchmarks.py` | Compare PAIRS with rate-only, binned and NRE-oracle posteriors | module docstring / `--help` |
| `run_binned_classifier.py` | PAIRS vs a binned ln(1+s/b) classifier fit: NLL, ACAUC, calibrated Z0, mu_95 | module docstring / `--help` |
| `check_llr_embedding.py` | Cheap check that the frozen Stage 1 embedding retains the 1-event LLR | module docstring / `--help` |
| `scan_embed_dim.py` | Sweep the embedding dimension l | module docstring / `--help` |

### κλ interval scripts (finding: [`../findings/2026-12-09-kl-belt-intervals.md`](../findings/2026-12-09-kl-belt-intervals.md))

All take `--output-dir outputs/mu15_lr3` (the trained PAIRS run: `checkpoints/config.json`, `stage3_best.pt`) and `--device mps`, train the legacy nominal-only classifier in-process (~60 s, seed 321), and write to a subfolder of the output dir. Run them one at a time (about 8 GB peak was seen for `run_z0_map.py`; the others were not measured). Documented in each module docstring.

| Script | Produces (`outputs/mu15_lr3/...`) | Runtime (MPS) | Used for |
| :--- | :--- | :--- | :--- |
| `run_kl_belt.py` | `kl_belt/{kl_belt.json, belt.npz, kl_belt.png}` | ~16 min | PAIRS-only belt over true κλ ∈ [−5, 10]; uncalibrated vs calibrated coverage; prior-edge failures |
| `run_kl_belt_cmp.py` | `kl_belt_cmp/{kl_belt_cmp.json, kl_belt_cmp.png}` | ~12 min | PAIRS vs `binned_marg` vs `binned_nom` at |κλ| ≤ 3, prior nuisances and ttbar +30% |
| `run_kl_belt_shifts.py` | `kl_belt_shifts/kl_belt_shifts.json` | ~19 min | nominal / ttbar +30% / Drell-Yan +30% belts (data behind the grant figure) |
| `make_kl_grant_figure.py` | `kl_belt_shifts/kl_sensitivity_grant.{png,pdf}` (`--lambda-axis`: `lambda_sensitivity_grant.*`) | seconds | grant figure, from `kl_belt_shifts.json` |
| `run_kl_binning_ablation.py` | `kl_binning_ablation/ablation.json` | ~6 min | does the binning limit the baseline? (no) |
| `run_kl_profiled_forecast.py` | `kl_profiled_forecast/forecast.json` | ~1.5 min | Asimov forecast of the nuisance-profiled binned fit (best case for the baseline) |
| `check_classifier_bin_calibration.py` | `classifier_bin_calibration/calibration.json` | ~1.5 min | per-bin calibration of the SM-trained score at other κλ and backgrounds |
| `run_kl_examples.py` | `kl_examples/kl_examples.png` | ~3 min | example posteriors and calibrated 68% sets |
| `run_kl_posteriors.py` | `kl_posteriors/{kl_posteriors.npz, .json, .png}` | ~2 min | early exploratory μ-free κλ posteriors (not calibrated) |

To reproduce the grant figure: `run_kl_belt_shifts.py`, then `make_kl_grant_figure.py`. Logs go to `outputs/mu15_lr3/<script>.log` when redirected.

## Layout of `pairs_bbtautau/`

| Module | Role |
| :--- | :--- |
| `config.py` | Config dataclasses (`PairsConfig` and its parts), device and seed helpers |
| `data.py` | CSV parsing, event selection, features, `.npz` cache, disjoint splits |
| `physics.py` | kappa_lambda reweighting, prior, nuisance models, event and dataset samplers |
| `models.py` | `PerEventEmbedder`, `ConditionalSplineFlow2D`, `PairsModel` |
| `stages.py` | Stage 1, Stage 2 and Stage 3 training, checkpoint I/O |
| `metrics.py` | NLL, RMAE, ACAUC, upper limits, calibrated Z0 |
| `benchmarks.py` | Reference posteriors, nominal classifier, binned-classifier likelihood |
| `plotting.py` | Diagnostic figures |

Design notes: [`WeightedPAIRS.md`](WeightedPAIRS.md) (importance-weighted Stage 1, MC-stat bootstrap), [`../Importance.md`](../Importance.md), [`../MCPlan.md`](../MCPlan.md), [`../TODO.md`](../TODO.md). Results: [`../FINDINGSSUMMARY.md`](../FINDINGSSUMMARY.md).
