# PAIRS Joint Amortized Inference for $HH \to b\bar{b}\tau^+\tau^-$

This directory implements **stat-only** joint amortized Bayesian inference over the di-Higgs signal strength $\mu_{HH}$ and Higgs self-coupling modifier $\kappa_\lambda$ using the **PAIRS** (*Pretraining Aggregators for Inference at aRbitrary Set-sizes*, [arXiv:2605.07972](https://arxiv.org/abs/2605.07972)) framework in PyTorch.

---

## 1. Big Picture

### Goal
Given a collider dataset $X_N = \{x_1, \dots, x_N\}$ of $N$ selected $b\bar{b}\tau^+\tau^-$ events at integrated luminosity $\mathcal{L} = 100\text{ fb}^{-1}$ (`--lumi 100000` pb$^{-1}$; $N$ is of order $10^4$ selected events, dominated by background — `run_pipeline.py` prints the exact per-process yields at start-up), we want the full 2D Bayesian posterior:
$$p(\mu_{HH}, \kappa_\lambda \mid X_N)$$
across a 2D uniform prior $\mu_{HH} \in [0, 10]$, $\kappa_\lambda \in [-5, 10]$ (defaults of `PriorConfig`; override with `--mu-min/--mu-max/--kl-min/--kl-max`), capturing both total event-count information and $\kappa_\lambda$-dependent event kinematics (e.g., breaking the quadratic yield symmetry around $\kappa_\lambda \approx 2.5$).

### Why PAIRS?
Training a Deep Set or Transformer posterior estimator end-to-end on $N \sim 16{,}500$ events per dataset requires $\mathcal{O}(B \cdot N)$ memory and compute on every gradient step. **PAIRS** decouples representation learning from dataset-scale density estimation in three stages:

1. **Stage 1 — Learn the per-event embedding $t_\omega$ at $N \in \{1, 2\}$:**
   Train a per-event encoder $t_\omega(x_i) \in \mathbb{R}^l$ and a conditional normalizing flow head $q_\phi(\theta \mid T_\omega(X_N), N)$ jointly on tiny sets ($N \in \{1, 2\}$) with masked mean-pool aggregation $T_\omega(X_N) = \frac{1}{N}\sum_{i=1}^N t_\omega(x_i)$. Under Theorem 1 of arXiv:2605.07972, optimality on $N \in \{1, 2\}$ recovers a sufficient statistic up to an affine transformation for *arbitrary* $N$.
2. **Stage 2 — Cache embeddings and dataset aggregates:**
   Freeze $t_\omega$, embed every MC event once, and build Poisson-sampled pseudo-datasets $\mathcal{D}_{\text{agg}} = \{(\theta^{(j)}, \bar{T}^{(j)}, N^{(j)})\}$ at $\mathcal{L} = 100\text{ fb}^{-1}$ from held-out MC pools.
3. **Stage 3 — Dataset-wide inference:**
   Finetune the 2D conditional normalizing flow head $q_\phi(\theta \mid \bar{T}, N)$ on the cached $(\bar{T}, N)$ summaries. Each gradient step is independent of $N$ and takes milliseconds.

> **Environment.** The project uses `uv` (`pyproject.toml` + `uv.lock`). Run `uv sync` once in `inference/`, then prefer `uv run ...` (e.g. `uv run pytest -v`, `uv run python run_pipeline.py ...`) over invoking `.venv/bin/...` directly.

### Current Strategy & Baseline Results
- **Scope & Nuisances:** Joint $(\mu_{HH}, \kappa_\lambda)$ inference with log-normal rate nuisances (`--nuisances norm`: `top/DYbb/ZH` $\sigma = 0.5$, `higgs` $\sigma = 0.2$, `HH` $\sigma = 0.06$) and optional JES/TES/JER shape nuisances (`--nuisances norm_shape`).
- **MC Cache & Disjoint Splits:** The generated sample sizes are recorded in the `n_gen=` line of each `rivet/*.csv.meta` file (current files: `top` 4,000,000; `DYbb` 4,000,000; `HH`/`HH-kl5` 500,000; `higgs` 500,000; `ZH` 100,000; see [rivet/README.md](../rivet/README.md)). `data.py` reads `n_gen` from `<name>.csv.meta` when present (falling back to `max(eventnumber)+1`). Each process is split `35% / 25% / 20% / 20%` into `train_s1 / train_s3 / val / test` (`DataConfig`, `split_seed=42`) with `1 / split_frac` weight compensation. The signal $K$-factor is set with `--k-factor` (default `1.0`; the baseline run below used `3.0`).
- **Stage 1 Strategy (Per-Event Embedder; code default $\ell = 16$, baseline run used $\ell = 256$):**
  - Trains at $N \in \{1, M\}$ (`--stage1-m-max`, default $M = 2$; fraction `--stage1-n2-frac`, default `0.5`, of sets use $N = M$).
  - **Two strategies, selected by `--stage1-iw / --no-stage1-iw` (code default: `--stage1-iw`, i.e. on):**
    - `--stage1-iw` (default): importance-weighted loss with a fixed 50/50 bkg/`HH` proposal $q_0$ at the target prior $\mu_{HH} \in [0, 10]$ (see [WeightedPAIRS.md](WeightedPAIRS.md); `ProcessSampler` in [physics.py](pairs_bbtautau/physics.py)).
    - `--no-stage1-iw --stage1-mu-max 150`: no importance weights; $\mu_{HH}$ is drawn from a widened range $[\mu_{\min}, 150]$ so small sets still contain signal. The baseline run below used this.
  - Supports user-pluggable per-event importance sampling via `EventImportanceSampler` in [physics.py](pairs_bbtautau/physics.py). With `--stage1-clf-is`, `train_stage1` fits a `NominalClassifierImportanceSampler` ([benchmarks.py](pairs_bbtautau/benchmarks.py)) that scores events with $s(x) = \sigma(\text{logit}(x))$; `ProcessSampler` then samples from a defensive mixture $q = \tfrac{1}{2}p + \tfrac{1}{2}q_{\text{score}}$ (with $q_{\text{score}} \propto p \cdot s$) and weights by $p/q$ (see [../Importance.md](../Importance.md) for the relation to the tilt derivation).
  - Optimizer: AdamW with linear warmup (`stage1_warmup_frac = 0.05`) followed by cosine decay (`_build_warmup_cosine_scheduler` in [stages.py](pairs_bbtautau/stages.py)), gradient clipping 1.0, early stopping on fixed validation sets (`--stage1-patience`).
- **Stage 2 & Stage 3 Strategy:**
  - Stage 2 embeds events once and builds Poisson-drawn datasets with MC bootstrap (`--stage2-mc-bootstrap`) to marginalize finite-MC variance.
  - Stage 3 trains the conditional spline flow head (`TrainConfig.stage3_on_the_fly = True`: when Stage 2 ran in the same invocation, `stage3_batches_per_epoch = 80` fresh batches per epoch are drawn from a `VectorizedAggregateSampler` over `train_s3`; otherwise it falls back to the cached `agg_train.pt` sets). Gaussian base by default; optional `--stage3-uniform-base` for `Uniform(-1, 1)^2` with `tail_bound=1.0` and free boundary derivatives, and `--stage3-logit-mu` for a logit transform on $\mu_{HH}$. Same warmup + cosine LR schedule as Stage 1 (`stage3_warmup_frac = 0.05`).
- **Statistical Calibration & Baseline (numbers from a past run, `outputs/norm_k3_l256_mu150_info`, Gaussian base; `outputs/` is git-ignored and the `_info` suffix refers to an informativeness-weighting option that has since been removed from the code):**
  - **Test NLL (physical units):** `2.4638` (vs. Uniform Prior `5.0106`)
  - **MAE / RMAE:** `1.6788` / `0.1679` ($\mu_{HH}$), `1.1314` / `0.0754` ($\kappa_\lambda$)
  - **Calibration (ACAUC, 0 = exact):** `0.0049` (2D HPD), `0.0043` ($\mu_{HH}$ marginal), `0.0138` ($\kappa_\lambda$ marginal)
  - **Discovery Significance ($Z_0^{\text{cal}}$):** Calibrated empirically against `bkg(mu=0)` null toys (`calibrate_discovery_significance` in [metrics.py](pairs_bbtautau/metrics.py)) to remove $\mu \ge 0$ boundary bias. On `1,000` prior-sampled null toys, the past run gave $Z_0^{\text{cal}} = 1.04\ [0.27, 2.20]$ for `PAIRS` on prior-sampled `SM(mu=1, kl=1)` vs `Binned(<=25b)+MCstat` at $2.27\ [1.08, 2.75]$. `run_pipeline.py` and `run_benchmarks.py` do not compute these numbers; `run_binned_classifier.py` (see "Binned-classifier comparison script" below) does, for both PAIRS and the binned classifier model.

---

## 2. Physics & Data Pipeline

- **Inputs:** CSV files `HH.csv`, `top.csv`, `DYbb.csv`, `ZH.csv`, `higgs.csv` (plus `<name>.csv.meta` with `n_gen=`) read from `--data-dir` (default: this `inference/` directory) and produced by Rivet (see [../rivet/README.md](../rivet/README.md); the signal is `HH.csv`). Columns are selected by header name, not position.. After selection, arrays are cached to `cache/bbtautau_2b2tau_maxjets<max_jets>_lumi<lumi>.npz` for sub-second reloads (`--cache-dir`; delete the file to force a rebuild).
- **Weights:** CSV weights are cross sections in $\text{pb}$. Expected yields at $\mathcal{L} = 100{,}000\text{ pb}^{-1}$ are normalized by $\mathcal{L} / N_{\text{gen}}$ where $N_{\text{gen}} = \max(\text{eventnumber}) + 1$.
- **$\kappa_\lambda$ Reweighting:** Exact quadratic interpolation for `HH`. `data.py` (`_read_weight_columns`) reads the `weight_kl<x>` columns by name (`p` = `.`, `m` = `-` in `<x>`), and maps any three distinct $\kappa_\lambda$ points onto the internal `(kl=1, kl=0, kl=2)` basis by Lagrange interpolation, so samples generated at any nominal $\kappa_\lambda$ (e.g. `HH-kl5`) and in any column order work. Additional points are used as a printed consistency check of the quadratic. The legacy header `weight_nom,weight_kl0,weight_kl2` is read with `weight_nom` as $\kappa_\lambda=1$. Note the `.npz` cache is not invalidated when a CSV changes; delete it after regenerating.
- **Event Selection** (applied on the full jet list before padding/truncating to `max_jets=12`):
  - Exactly $2$ $b$-tagged jets and $2$ $\tau$-tagged (non-$b$) jets
  - $m_{bb\tau\tau} > 200\text{ GeV}$, $75 < m_{bb} < 150\text{ GeV}$, $50 < m_{\tau\tau} < 125\text{ GeV}$
- **Stage 1 Signal Contrast:** At $100\text{ fb}^{-1}$ SM $HH$ is a tiny fraction of the selected events (tens of events vs. tens of thousands of background; exact yields are printed by `run_pipeline.py`). Stage 1 either uses `--stage1-iw` (default) with a 50/50 `HH`/background proposal at the target prior $\mu_{HH} \in [0, 10]$, or widens $\mu_{HH} \le 150$ (`--no-stage1-iw --stage1-mu-max 150`), optionally paired with `--stage1-clf-is` for defensive per-event importance sampling.
- **Finite-MC Regularization:** Stage 2/3 applies Poisson MC bootstrap (`--stage2-mc-bootstrap`, on by default) to marginalize finite-MC statistical variance cleanly.

---

## 3. Code Structure

- `run_pipeline.py` — CLI entrypoint (`--stage {all,prepare,stage1,stage2,stage3,eval}`; see the stage table and flag tables in Section 5)
- `run_binned_classifier.py` — PAIRS vs binned $\ln(1+s/b)$ nominal-classifier analysis on identical test sets (NLL, ACAUC, calibrated $Z_0$, $\mu_{95}$).
- `run_benchmarks.py` — Reference/oracle posterior comparison (`rate_only`, `binned_2d`, optional `--with-nre-oracle`, and trained PAIRS from `<output-dir>/checkpoints/stage3_best.pt` if present; supports `--smoke`). Writes `benchmarks.json` and `figs/benchmark_comparison.png`.
- `scan_embed_dim.py` — Embedding dimension $\ell$ sweep across seeds (defaults `--embed-dims 2 4 8 12 16 32 64`, `--seeds 123`; supports `--smoke`)
- `check_llr_embedding.py` — Cheap Stage 1 sufficiency check: compares raw-event oracle $\ln(p_s/p_b)$ vs. linear/MLP probes on frozen $t_\omega(x)$
- `pairs_bbtautau/`
  - `config.py` — `PriorConfig`, `DataConfig`, `ModelConfig`, `TrainConfig`, `NuisanceConfig`, `PairsConfig`, device/seed helpers
  - `data.py` — CSV parsing, event selection, feature engineering, `.npz` caching, 4-way disjoint splitting
  - `physics.py` — quadratic $\kappa_\lambda$ reweighting, `UniformPrior2D`, `NuisanceModel`, `EventImportanceSampler` protocol, `ProcessSampler`
  - `models.py` — `PerEventEmbedder`, `ConditionalSplineFlow2D`, `PairsModel`
  - `stages.py` — Stage 1 training (with optional custom `importance_sampler`), Stage 2 embedding & Poisson aggregate caching, Stage 3 flow finetuning
  - `benchmarks.py` — `NominalClassifier`, `NominalClassifierImportanceSampler`, `BinnedClassifierNuisanceModel` (1D binned Poisson likelihood on $\ln(1+s/b)$ with nuisance marginalization and moment-matched Gamma-Poisson MC-stat), Rate-only baseline, `BinnedLikelihoodModel` (2D $(m_{bb\tau\tau}, m_{bb})$ Poisson likelihood), and $N=1$ NRE unbinned oracle
  - `metrics.py` — physical-unit Test NLL, MAE/RMAE, 2D HPD & 1D marginal ACAUC, `compute_mu_upper_limits_and_q0`, `calibrate_discovery_significance`
  - `plotting.py` — loss curves, yield curve, SM & grid 2D posterior contours, recovery/pulls, calibration plot
- `tests/test_pairs.py` — unit and smoke tests

---

## 4. Neural Network Architectures & Features

### Input Representation
- **Per-jet features (`11` dims, up to `max_jets=12` with boolean `jet_mask`):**
  - Tags (3): `btagged`, `ctagged`, `tautagged`
  - Kinematics (8): $\log(p_T / 50)$, $\eta$, $\cos\phi$, $\sin\phi$, $\log(|p| / 50)$, $p_x/100$, $p_y/100$, $p_z/100$
- **Event-level invariants (`16` dims, computed from the unclipped jet collection):**
  - $\log(m_{bb\tau\tau}/300)$, $m_{bb\tau\tau}/300$, $m_{bb}/125$, $m_{\tau\tau}/100$, $\log((p_{T,bb}+1)/100)$, $\log((p_{T,\tau\tau}+1)/100)$, $\log((p_{T,bb\tau\tau}+1)/50)$, $\Delta R_{bb}$, $\Delta R_{\tau\tau}$, $|\Delta\phi_{bb,\tau\tau}|$, $\log(H_T/200)$, $n_{\text{jets}}/5$, and $\log(p_T/50)$ for leading/subleading $b$-jets and $\tau$-jets.

### Per-Event Embedder $t_\omega : \mathcal{X} \to \mathbb{R}^l$ (`PerEventEmbedder`)
Designed without `BatchNorm` (using `LayerNorm` + `SiLU`, `dropout=0.12`) for variable set-size stability:
1. **Jet Projection:** `Linear(11 -> 64) -> LayerNorm -> SiLU` (masked).
2. **Set Transformer over Jets:** `2` pre-norm `SetTransformerJetBlock` layers (`MultiheadAttention` with `embed_dim=64`, `num_heads=4`, key padding mask + `FFN(64 -> 128 -> 64)`), followed by masked mean pooling across valid jets (`-> 64`).
3. **Event Fusion & Residual MLP:** Concatenate pooled jet vector (`64`) + event invariants (`16`) $\to$ `Linear(80 -> 128) -> LayerNorm -> SiLU` $\to$ `2` pre-norm `ResidualMLPBlock(128)` layers $\to$ `LayerNorm -> SiLU`.
4. **Unconstrained Output Projection:** `Linear(128 -> l)` with **no** activation or softmax (`embed_dim=16` by default, `ModelConfig.embed_dim`), satisfying Assumption A3 of PAIRS Theorem 1.

### Set Aggregator $T_\omega(X_N)$
- Masked mean pooling: $T_\omega(X_N) = \frac{1}{N} \sum_{i=1}^N t_\omega(x_i) \in \mathbb{R}^l$ (returns $\mathbf{0}$ if $N=0$).
- Conditioning vector passed to the flow head: `[T_bar, N_enc]`, where `N_enc = N / 2` in Stage 1 and standardized $\log(N + 1)$ in Stage 3 (with standardized $\bar{T}$ in Stage 3).

### Conditional Normalizing Flow Head $q_\phi(\theta \mid \bar{T}, N)$ (`ConditionalSplineFlow2D`)
- **Targets:** $\theta = (\mu_{HH}, \kappa_\lambda)$ standardized to zero mean and unit variance using prior moments, with $-\sum_j \log \sigma_j$ added to `log_prob` for exact NLL in physical units.
- **Context Network:** `Linear(l + 1 -> 64) -> SiLU -> Linear(64 -> 64) -> SiLU`.
- **Flow Transforms:** `4` alternating `RationalQuadraticCoupling2D` layers (transforming $\mu_{HH}$ then $\kappa_\lambda$, etc.) over a standard 2D Gaussian base $\mathcal{N}(0, I_2)$ (or `Uniform(-1, 1)^2` with `--stage3-uniform-base` and free boundary derivatives):
  - Conditioner per coupling layer: `Linear(1 + 64 -> 64) -> SiLU -> 1 ResidualMLPBlock(64) -> SiLU -> Linear(64 -> 3K - 1)` (`3K + 1` for uniform base, near-identity initialized).
  - Spline: `K = 10` rational-quadratic bins on `[-3.5, 3.5]` with linear identity tails outside (`[-1, 1]` for uniform base).

---

## 5. Usage

```bash
cd inference
uv sync                      # once; installs the locked environment

# Run unit and smoke tests
uv run pytest -v

# Run full Stage 1 -> Stage 2 -> Stage 3 -> Evaluation pipeline (default config)
uv run python run_pipeline.py --stage all

# Re-run only Stage 2 (needs outputs/checkpoints/stage1_best.pt)
uv run python run_pipeline.py --stage stage2

# Re-run Stage 3 only, e.g. after changing Stage 3 settings; uses the cached Stage 2 aggregates
uv run python run_pipeline.py --stage stage3 --stage3-epochs 120

# Evaluate a trained Stage 3 checkpoint (needs outputs/checkpoints/stage3_best.pt and stage2_cache/agg_test.pt)
uv run python run_pipeline.py --stage eval

# Settled production run (norm nuisances, l=256, Stage 1 mu<=150 + NominalClassifier IS, 95% N=2, ~25 min Stage 1)
uv run python run_pipeline.py --stage all \
  --nuisances norm --k-factor 3.0 --embed-dim 256 \
  --no-stage1-iw --stage1-mu-max 150 --stage1-clf-is \
  --stage1-n2-frac 0.95 --stage1-epochs 60 --stage1-batches 200 --stage1-patience 25 \
  --stage2-mc-bootstrap --device mps \
  --output-dir outputs/norm_k3_l256_mu150_clf_is_n2_95

# Cheap Stage 1 embedding sufficiency check (~20s on MPS): raw oracle vs frozen t_omega(x) ln(p_s/p_b)
# (embed_dim / k_factor are read from config.json next to the checkpoint)
uv run python check_llr_embedding.py --device mps \
  --checkpoint outputs/norm_k3_l256_mu150_clf_is_n2_95/checkpoints/stage1_best.pt \
  --output-dir outputs/norm_k3_l256_mu150_clf_is_n2_95

# Reference/oracle benchmarks on the same test sets (add --with-nre-oracle for the N=1 NRE oracle);
# lumi/k-factor/embed-dim come from <output-dir>/checkpoints/config.json
uv run python run_benchmarks.py --output-dir outputs/norm_k3_l256_mu150_clf_is_n2_95

# Embedding-dimension sweep
uv run python scan_embed_dim.py --embed-dims 8 16 32 64 --seeds 123 124
```

### What each `--stage` does

`run_pipeline.py` gates each step independently (`--stage` selects exactly one of these, or `all`):

| `--stage` | Runs | Needs / notes |
| :--- | :--- | :--- |
| `prepare` | Load/parse CSVs, selection, `.npz` cache, 4-way split, yield plot (`figs/yields_vs_kl`); then exits | |
| `stage1` | Stage 1 only (embedder + flow head at $N \in \{1, M\}$) | writes `checkpoints/stage1_best.pt` |
| `stage2` | Stage 2 only (embed all events, build and cache Poisson aggregates) | loads `stage1_best.pt`; writes `stage2_cache/` |
| `stage3` | Stage 3 only (flow-head finetuning) | loads `stage1_best.pt` and the **cached** Stage 2 aggregates `stage2_cache/agg_{train,val}.pt` (so Stage 2 must have been run before). It prints a warning and trains on the cached `agg_train.pt` sets only; on-the-fly Stage 3 sampling from `train_s3` requires Stage 2 in the same invocation (`--stage all`). |
| `eval` | Evaluation + metrics + plots only | requires `checkpoints/stage3_best.pt` (clear error if missing) and `stage2_cache/agg_test.pt` |
| `all` | `stage1` -> `stage2` -> `stage3` -> `eval` | |

There is no combined "Stage 2 -> Stage 3 -> Eval" option: to redo those steps, invoke `--stage stage2`, `--stage stage3`, and `--stage eval` in turn.

Outputs are written under `--output-dir` (default `outputs/`): `checkpoints/stage1_best.pt`, `checkpoints/stage3_best.pt` (each with a `config.json` next to it), `stage2_cache/` (`event_embeddings.pt`, `agg_train.pt`, `agg_val.pt`, `agg_test.pt`, `agg_benchmarks.pt`), `metrics.json`, and diagnostic figures in `figs/`.

`run_benchmarks.py` loads `<output-dir>/checkpoints/config.json` (written by `run_pipeline.py` next to the checkpoints) when present; in that case `--lumi`, `--k-factor`, `--data-dir`, `--cache-dir` are **ignored** and lumi, k-factor, embed_dim, etc. come from the saved config. If absent it warns and uses the defaults/CLI values. The PAIRS row uses `checkpoints/stage3_best.pt` if it exists. The NRE oracle's $\mu$ training range defaults to the prior's `mu_max` (`train_nre_oracle(..., mu_max_train=None)`, i.e. 10; previously hard-coded to 300).

`check_llr_embedding.py` defaults: `--checkpoint outputs/checkpoints/stage1_best.pt`, `--output-dir outputs`, `--epochs 15`. It reads `config.json` next to the checkpoint for `embed_dim`/`k_factor`; `--embed-dim` (default `None`) is only a fallback when no `config.json` exists.

`load_checkpoint` warns about missing/unexpected state-dict keys. With `--stage3-logit-mu`, the 2D-HPD ACAUC/coverage now include the logit Jacobian (an earlier bug biased past logit-$\mu$ HPD numbers). `scan_embed_dim.py` plots the mean with min/max across seeds. The yields plot applies `k_factor` and labels the configured lumi; the posterior-contour plot is titled "Nearest-to-SM" if there is no exact $(1,1)$ benchmark.

### `run_pipeline.py` flags (defaults from the argparse definitions)

| Group | Flags (default) |
| :--- | :--- |
| Paths / runtime | `--data-dir` (`inference/`), `--cache-dir` (`inference/cache`), `--output-dir` (`inference/outputs`), `--device {auto,cpu,mps,cuda}` (`auto`), `--seed` (`123`) |
| Physics / prior | `--lumi` (`100000` pb$^{-1}$), `--k-factor` (`1.0`, multiplies HH weights), `--max-jets` (`12`), `--mu-min/--mu-max` (`0`/`10`), `--kl-min/--kl-max` (`-5`/`10`) |
| Architecture | `--embed-dim` (`16`), `--flow-transforms` (`4`), `--flow-hidden-dim` (`64`, also the context hidden dim), `--flow-bins` (`10`) |
| Stage 1 | `--stage1-epochs` (`30`), `--stage1-batches` (`150`), `--stage1-batch-size` (`512`), `--stage1-val-sets` (`8192`), `--stage1-lr` (`5e-4`), `--stage1-patience` (`10`), `--stage1-mu-max` (`0` = use target prior; only meaningful with `--no-stage1-iw`), `--stage1-m-max` (`2`), `--stage1-n2-frac` (`0.5`), `--stage1-iw/--no-stage1-iw` (**on**), `--stage1-clf-is/--no-stage1-clf-is` (off) |
| Stage 2 | `--stage2-train-sets` (`20000`), `--stage2-val-sets` (`4000`), `--stage2-test-sets` (`2000`), `--stage2-mc-bootstrap/--no-stage2-mc-bootstrap` (**on**) |
| Stage 3 | `--stage3-epochs` (`80`), `--stage3-batch-size` (`256`), `--stage3-lr` (`4e-4`), `--stage3-patience` (`15`), `--no-stage3-reinit-head`, `--stage3-logit-mu` (off), `--stage3-uniform-base` (off) |
| Nuisances | `--nuisances {stat_only,norm,norm_shape}` (`stat_only`), `--bkg-norm-sigma` (`0.50`, applies to `top`/`DYbb`/`ZH`; `higgs` uses `min(0.20, bkg_norm_sigma)`, i.e. capped at 0.20), `--hh-norm-sigma` (`0.06`), `--jes-sigma` (`0.03`), `--tes-sigma` (`0.03`), `--jer-sigma` (`0.05`) |
| Evaluation | `--eval-samples` (`1000`) |

### `run_benchmarks.py` flags

`--data-dir`, `--cache-dir`, `--output-dir` (as above), `--lumi` (`100000`), `--k-factor` (`1.0`), `--n-test-sets` (`500`), `--n-mu-grid` (`61`), `--n-kl-grid` (`71`), `--with-nre-oracle` (off), `--nre-epochs` (`15`), `--nre-batches` (`120`), `--seed` (`123`), `--device`, `--smoke` (24 test sets, 21x25 grid, tiny NRE; writes `benchmarks_smoke.json`).

### Binned-classifier benchmark settings

The nominal classifier and the `ln(1+s/b)` binned fit live in [benchmarks.py](pairs_bbtautau/benchmarks.py) (library code, not wired into either CLI):

- `train_nominal_classifier`: 50/50 `HH`($\kappa_\lambda=1$) vs background classifier; AdamW (`lr=5e-4`) with `CosineAnnealingLR` (`eta_min=1e-5`), early stopping (`patience=15` by default, `10` when called through `NominalClassifierImportanceSampler.fit`), and an optional wall-clock cap `max_seconds` (default `None` in `train_nominal_classifier`; `NominalClassifierImportanceSampler.fit` passes `max_seconds=180.0`, `epochs=30`, `batches_per_epoch=150`).
- `BinnedClassifierNuisanceModel`: starts from `n_bins=25` equal-width bins of $\ln(1+s/b)$ between 0 and the 98% quantile of signal scores (open-ended first/last bins), then merges bins from the highest score downward until every bin has at least `min_sb_per_bin=0.5` expected signal-plus-background events; templates are marginalized over `n_nuis_samples=64` nuisance draws, with MC-stat terms from per-bin $\sum w^2$ templates (a moment-matched Gamma-Poisson, not an exact Barlow–Beeston treatment).

### Binned-classifier comparison script (`run_binned_classifier.py`)

```bash
uv run python run_binned_classifier.py --output-dir outputs/default --device mps
```

Loads `<output-dir>/checkpoints/config.json` (lumi, k-factor, prior, data paths, model size), `stage3_best.pt` and `stage2_cache/agg_test.pt`. It trains a `NominalClassifier` on `train_s1` (validated on `val`) at the nominal nuisance point, builds `BinnedClassifierNuisanceModel` (templates from `train_s3`) and evaluates both methods on test-split datasets:

- **prior sets**: the same theta draws as the PAIRS `agg_test` (events re-sampled; PAIRS is re-evaluated on exactly these sets, and also reported on the cached `agg_test`): test NLL, RMAE, ACAUC (2D HPD, mu and kl marginals);
- **null sets** ($\mu=0$, $\kappa_\lambda\sim$ prior) and **SM sets** ($\mu=1,\kappa_\lambda=1$): kl-marginalised $p(\mu\mid X)$ on the grid gives $q_0$, calibrated $Z_0$ (`calibrate_discovery_significance`) and 95% upper limits $\mu_{95}$ (`compute_mu_upper_limits_and_q0`), identically for both methods.

Flags: `--output-dir`, `--n-bins 25`, `--min-sb-per-bin 0.5`, `--binned-nuisances {nominal,config}` (default `nominal`; `config` marginalises the saved nuisance model with `--n-nuis-samples 64`), `--no-mc-stat`, `--clf-epochs 30 --clf-batches 150 --clf-patience 10`, `--n-null-sets 1000`, `--n-sm-sets 1000`, `--n-mu-grid 61 --n-kl-grid 71`, `--eval-samples 1000`, `--seed`, `--device`. Outputs: `<output-dir>/binned_classifier/comparison.json` and `figs/pairs_vs_binned.png`. Caveat: test datasets are always drawn at the nominal nuisance point (no nuisance shifts of the data), so for `norm`/`norm_shape` runs the comparison is not a test of nuisance robustness.

### Standard Verification Checklist (Per Training Run)

Run these lightweight checks on every new Stage 1 and Stage 3 training:

- **After Stage 1:**
  1. **Loss convergence (`outputs/figs/stage1_loss.png`):** Confirm `val_nll` drops below the prior baseline without premature overfitting.
  2. **1-event LLR sufficiency (`check_llr_embedding.py`):** Confirm linear/MLP probes on frozen $t_\omega(x)$ match the raw-event oracle $\ln(p_s/p_b)$ (AUC within ~0.01–0.02 of raw oracle, Pearson $r \gtrsim 0.94$).
- **After Stage 3:**
  3. **Loss convergence (`outputs/figs/stage3_loss.png`):** Confirm `val_nll` converges cleanly below `5.011` (uniform prior) with a small train–val gap.
  4. **Calibration (`outputs/figs/calibration_acauc.png`, `metrics.json`):** Check 2D HPD and 1D marginal ACAUC ($\lesssim 0.03$).
  5. **Recovery & pulls (`outputs/figs/predicted_vs_true.png`):** Check unbiasedness in high-signal regimes and pull widths.
  6. **Physics contours & benchmarks (`posterior_sm.png`, `posterior_contours_grid.png`, `run_benchmarks.py`):** Check the expected 95% upper limit on $\mu_{HH} \mid \kappa_\lambda = 1$, $\kappa_\lambda$ symmetry breaking, and Test NLL gain over `rate_only`.

---

## 6. Planned Next Steps

1. **Verify Optimality Against Reference Posteriors & Embedding Sufficiency (Beyond Coverage)**
   - **Cheap 1-event LLR sufficiency check (`check_llr_embedding.py`):** Recommended diagnostic for every new run (~20s on MPS) — verifies that linear/MLP probes on frozen $t_\omega(x)$ recover the raw-event oracle $\ln(p_s/p_b)$ (a past baseline run achieved `AUC = 0.941` vs. raw `0.950`, $r = 0.954$).
   - **Rate-only analytical baseline:** Compute the exact Poisson-count posterior $p(\theta \mid N)$ on the test set to quantify the pure kinematic gain from $\bar{T}$.
   - **Binned likelihood reference:** Evaluate exact binned Poisson posteriors (e.g. in $(m_{bb\tau\tau}, m_{bb})$ or a learned classifier score) on benchmark test points.
   - **Stat-only unbinned NRE / likelihood-ratio oracle:** Because events are conditionally independent given $\theta$ in the stat-only setting, an $N=1$ classifier/likelihood-ratio oracle gives a direct grid/MCMC reference for $\log p(X_N \mid \theta) = \log \mathrm{Pois}(N \mid \Lambda(\theta)) + \sum_{i=1}^N \log r(x_i \mid \theta)$ to test whether PAIRS converges to *the* true posterior and separate any PAIRS approximation gap from physics/MC limits.
2. **Embedding Dimension $\ell$ Scan**
   - `scan_embed_dim.py` sweeps `--embed-dims` (default $\ell \in \{2, 4, 8, 12, 16, 32, 64\}$, default single seed `123`; pass `--seeds` for more)  and compare Stage 1 Val NLL, Stage 3 Test NLL, RMAE, and ACAUC to locate the sufficiency saturation threshold ($\ell \ge k$ in Theorem 1 / Corollary 2).
3. **MC Statistics, Signal Normalization, and Preselection (including 300 $\text{fb}^{-1}$ Target)**
   - **Expanded MC:** Generated sample sizes are tracked in `rivet/*.csv.meta` (`n_gen=`); see [../MCPlan.md](../MCPlan.md) for the effective-luminosity targets ($L_{\text{eff, split}} \ge 5 \times L$ per 20% split) and the generation plan. The $L_{\text{eff}}$ figures quoted there were computed for an earlier, smaller cache (e.g. 2.5M `top`, 500k `DYbb`) and have not been recomputed for the current `n_gen` values.
   - **NNLO+NNLL $HH$ $K$-factor & experimental benchmark:** `HH` is generated at LO with `loop_sm_hh` (`--k-factor` rescales it; the baseline run used `3.0`). A past run reported $\mu_{HH}^{95\%} = 9.35$ at $\kappa_\lambda = 1$ with the LO normalization (as reported in earlier notes; not re-verified) against ATLAS `3.9` ($139\text{ fb}^{-1}$) and CMS `5.2` ($138\text{ fb}^{-1}$); treat the comparison as indicative only.
   - **Preselection:** Done upstream in `rivet/tautaujets.cc` ($\ge 4$ jets, $\ge 2$ $b$-tagged, $\ge 2$ $\tau$-tagged), with `n_gen` recorded in `<csv>.meta` so normalization is unaffected; the exact $2b + 2\tau$ and mass-window selection is still applied offline in `data.py`. Tighter kinematic cuts to suppress `top`/`DYbb` remain to be explored.
4. **Nuisance Parameters**
   - Set-level nuisance parameters $\psi$ are implemented in [physics.py](pairs_bbtautau/physics.py) (`build_nuisance_model`): `--nuisances norm` adds log-normal process-rate multipliers and `norm_shape` adds JES/TES/JER shape nuisances. Open items: validating the shape-nuisance runs end to end and adding further systematics (e.g. top `sumET`, tagging, fakes; see [../TODO.md](../TODO.md)).

