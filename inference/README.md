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
| `make_kl_summary_figure.py` | `outputs/mu15_lr3/kl_summary/kl_summary.{png,pdf}` | seconds | belt length vs κλ and coverage-matched ratio bars, from `kl_profile_sup.json` and `kl_matched*.json` |
| `make_kl_grant_figure_matched.py` | `outputs/mu15_lr3/kl_summary/kl_grant_matched.{png,pdf}` | seconds | headline figure: coverage-matched 68% κλ length, PAIRS (mean and min–max over `outputs/head_s*/`) vs 5-seed profiled baseline, two panels (nominal / DYbb +30%), κλ ∈ [−1, 6]; needs `run_kl_matched.py --modes "nominal,DY+30%" --kl-true=-1,0,1,2,3,4,5,6` outputs (`*_klwide*.json`, plus the same for each `outputs/head_s*/`) |
| `make_attribution_figure.py` | `outputs/mu15_lr3/kl_summary/attribution.{png,pdf}` | seconds | Z0 attribution (baseline, PAIRS, μ-only A′, narrow-window A) and nuisance-training bars; PAIRS = 5-head mean with min–max |
| `run_kl_binning_ablation.py` | `kl_binning_ablation/ablation.json` | ~6 min | does the binning limit the baseline? (no) |
| `run_kl_profiled_forecast.py` | `kl_profiled_forecast/forecast.json` | ~1.5 min | Asimov forecast of the nuisance-profiled binned fit (best case for the baseline) |
| `check_classifier_bin_calibration.py` | `classifier_bin_calibration/calibration.json` | ~1.5 min | per-bin calibration of the SM-trained score at other κλ and backgrounds |
| `run_kl_baseline_seeds.py` | `kl_baseline_seeds/{clf_*.pt, kl_baseline_seeds.json}` | ~10 min (+ ~15 min training, first time) | 5 seeds × {short, long} nominal-only classifiers vs PAIRS on identical toys; interval length mean ± spread ([PAIRSvsClassifier](../findings/PAIRSvsClassifier.md)) |
| `run_kl_profile_sup.py` | `kl_profile_sup/kl_profile_sup.json` | ~37 min (MPS, 6 GB) | profiled binned baseline; own / supremum-over-ψ / prior-predictive belts for PAIRS, marginalised and profiled baselines ([PAIRSvsClassifier](../findings/PAIRSvsClassifier.md)) |
| `run_kl_matched.py` | `kl_matched/kl_matched*.json`, `kl_matched/profile_templates_s<seed>*.{png,json}` | ~8–10 min (MPS, 6 GB) | coverage-matched 68%/95% interval lengths (belt level inverted on the VAL pool); `--output-dir` selects any PAIRS run, trains its own classifier. The profiled baseline is a Barlow–Beeston fit (`--no-bb` = plain Poisson) on bins merged to ≤ `--max-mc-err` (default 30%) background MC error and ≥ `--min-sb` s+b events; toys carry the rate nuisances plus a per-group Poisson bootstrap of the toy pool (MC-stat; `--no-mc-bootstrap` to disable), identically for PAIRS and the baseline. Always writes the template figure (per-process backgrounds, HH at κλ = 1, 3, −1, MC-stat bands, s/b, relative MC error vs ln(1+s/b)) ([PAIRSvsClassifier](../findings/PAIRSvsClassifier.md)) |
| `run_kl_bin_scan.py` | `kl_bin_scan/{bin_scan.json, profile_templates_*.png}` | ~25 min (MPS) | chooses the baseline's bin count: coverage-matched 68% length of the Barlow–Beeston profiled fit vs merging setting, TEST-pool toys only (so the VAL-pool final numbers are not tuned on), 3 classifier seeds |
| `run_psi_fisher_route2.py` | `psi_fisher_route2/psi_fisher_route2.json` | ~8 min (MPS, 5 GB) | how tightly the data constrain the rate nuisances ψ, from the (μ, κλ) posteriors of the nuisance-free and nuisance-trained PAIRS runs (impacts and posterior-width inflation; §4.6 of the findings) |
| `run_kl_examples.py` | `kl_examples/kl_examples.png` | ~3 min | example posteriors and calibrated 68% sets |
| `run_kl_posteriors.py` | `kl_posteriors/{kl_posteriors.npz, .json, .png}` | ~2 min | early exploratory μ-free κλ posteriors (not calibrated) |

Extra PAIRS flow heads on one embedder (cheap, ~35 min each on MPS, peak 4.3 GB): create `outputs/head_s<N>/checkpoints/`, copy `stage1_best.pt` and `config.json` from `outputs/mu15_lr3/checkpoints/` plus `kl_baseline_seeds/`, then `uv run python run_pipeline.py --stage from_stage2 --config-json outputs/mu15_lr3/checkpoints/config.json --seed N --device mps --output-dir outputs/head_s<N>`, followed by `run_kl_matched.py` (add `--modes "nominal,ttbar+30%,DY+30%"` for the grant figure; `--modes` accepts nominal, prior, ttbar+30%, DY+30%; results also store `length_by_kl`) and `run_z0_map.py` with the same `--output-dir`. Other options: `run_pipeline.py --override SECTION.FIELD=JSON` and `--split-seed`; `run_z0_map.py`/`run_kl_matched.py --nuis-config`; `model.theta_dims=1` gives a μ-only flow (`ConditionalSplineFlow1D`).

To reproduce the grant figure (earlier version): `run_kl_belt_shifts.py`, then `make_kl_grant_figure.py`. Logs go to `outputs/mu15_lr3/<script>.log` when redirected.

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
