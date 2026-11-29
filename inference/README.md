# PAIRS Joint Amortized Inference for $HH \to b\bar{b}\tau^+\tau^-$

This directory implements **stat-only** joint amortized Bayesian inference over the di-Higgs signal strength $\mu_{HH}$ and Higgs self-coupling modifier $\kappa_\lambda$ using the **PAIRS** (*Pretraining Aggregators for Inference at aRbitrary Set-sizes*, [arXiv:2605.07972](https://arxiv.org/abs/2605.07972)) framework in PyTorch.

---

## 1. Big Picture

### Goal
Given a collider dataset $X_N = \{x_1, \dots, x_N\}$ of $N$ selected $b\bar{b}\tau^+\tau^-$ events at integrated luminosity $\mathcal{L} = 100\text{ fb}^{-1}$ ($N \approx 16{,}500$), we want the full 2D Bayesian posterior:
$$p(\mu_{HH}, \kappa_\lambda \mid X_N)$$
across a 2D uniform prior $\mu_{HH} \in [0, 10]$, $\kappa_\lambda \in [-5, 10]$, capturing both total event-count information and $\kappa_\lambda$-dependent event kinematics (e.g., breaking the quadratic yield symmetry around $\kappa_\lambda \approx 2.5$).

### Why PAIRS?
Training a Deep Set or Transformer posterior estimator end-to-end on $N \sim 16{,}500$ events per dataset requires $\mathcal{O}(B \cdot N)$ memory and compute on every gradient step. **PAIRS** decouples representation learning from dataset-scale density estimation in three stages:

1. **Stage 1 — Learn the per-event embedding $t_\omega$ at $N \in \{1, 2\}$:**
   Train a per-event encoder $t_\omega(x_i) \in \mathbb{R}^l$ and a conditional normalizing flow head $q_\phi(\theta \mid T_\omega(X_N), N)$ jointly on tiny sets ($N \in \{1, 2\}$) with masked mean-pool aggregation $T_\omega(X_N) = \frac{1}{N}\sum_{i=1}^N t_\omega(x_i)$. Under Theorem 1 of arXiv:2605.07972, optimality on $N \in \{1, 2\}$ recovers a sufficient statistic up to an affine transformation for *arbitrary* $N$.
2. **Stage 2 — Cache embeddings and dataset aggregates:**
   Freeze $t_\omega$, embed every MC event once, and build Poisson-sampled pseudo-datasets $\mathcal{D}_{\text{agg}} = \{(\theta^{(j)}, \bar{T}^{(j)}, N^{(j)})\}$ at $\mathcal{L} = 100\text{ fb}^{-1}$ from held-out MC pools.
3. **Stage 3 — Dataset-wide inference:**
   Finetune the 2D conditional normalizing flow head $q_\phi(\theta \mid \bar{T}, N)$ on the cached $(\bar{T}, N)$ summaries. Each gradient step is independent of $N$ and takes milliseconds.

### Current Strategy & Baseline Results
- **Scope & Nuisances:** Joint $(\mu_{HH}, \kappa_\lambda)$ inference with log-normal rate nuisances (`--nuisances norm`: `top/DYbb/ZH` $\sigma = 0.5$, `higgs` $\sigma = 0.2$, `HH` $\sigma = 0.06$) and optional JES/TES/JER shape nuisances (`--nuisances norm_shape`).
- **Expanded MC Cache & Disjoint Splits:** `4M` `top`, `4M` `DYbb`, `500k` `HH`, `500k` `higgs`, `100k` `ZH` (NNLO $K = 3.0$), split `35% / 25% / 20% / 20%` into `train_s1 / train_s3 / val / test` with `1 / split_frac` weight compensation.
- **Stage 1 Strategy (Per-Event Embedder, $\ell = 256$):**
  - Trains at $N \in \{1, 2\}$ with widened signal range (`--no-stage1-iw --stage1-mu-max 150`).
  - Supports user-pluggable per-event importance sampling via `EventImportanceSampler` in [physics.py](pairs_bbtautau/physics.py). With `--stage1-clf-is`, a `NominalClassifierImportanceSampler` scores events with $s(x) = \sigma(\text{logit}(x))$ and samples from the defensive mixture $q_p = \tfrac{1}{2}p_p + \tfrac{1}{2}q_{p,\text{clf}}$, keeping importance weights bounded in $(0, 2^N]$ for unbiased convergence.
- **Stage 2 & Stage 3 Strategy:**
  - Stage 2 embeds events once and builds Poisson-drawn datasets with MC bootstrap (`--stage2-mc-bootstrap`) to marginalize finite-MC variance.
  - Stage 3 trains the conditional spline flow head on-the-fly over `train_s3` (Gaussian base default; optional `--stage3-uniform-base` for `Uniform(-1, 1)^2` with `tail_bound=1.0` and free boundary derivatives).
- **Statistical Calibration & Baseline (`outputs/norm_k3_l256_mu150_info`, Gaussian base):**
  - **Test NLL (physical units):** `2.4638` (vs. Uniform Prior `5.0106`)
  - **MAE / RMAE:** `1.6788` / `0.1679` ($\mu_{HH}$), `1.1314` / `0.0754` ($\kappa_\lambda$)
  - **Calibration (ACAUC, 0 = exact):** `0.0049` (2D HPD), `0.0043` ($\mu_{HH}$ marginal), `0.0138` ($\kappa_\lambda$ marginal)
  - **Discovery Significance ($Z_0^{\text{cal}}$):** Calibrated empirically against `bkg(mu=0)` null toys (`calibrate_discovery_significance` in [metrics.py](pairs_bbtautau/metrics.py)) to remove $\mu \ge 0$ boundary bias. On `1,000` prior-sampled null toys, `PAIRS` achieves $Z_0^{\text{cal}} = 1.04\ [0.27, 2.20]$ on prior-sampled `SM(mu=1, kl=1)` vs `Binned(<=25b)+MCstat` at $2.27\ [1.08, 2.75]$.

---

## 2. Physics & Data Pipeline

- **Inputs:** CSV files (`HH.csv`, `top.csv`, `DYbb.csv`, `ZH.csv`, `higgs.csv`) produced by Rivet, cached after selection to `cache/*.npz` for sub-second reloads.
- **Weights:** CSV weights are cross sections in $\text{pb}$. Expected yields at $\mathcal{L} = 100{,}000\text{ pb}^{-1}$ are normalized by $\mathcal{L} / N_{\text{gen}}$ where $N_{\text{gen}} = \max(\text{eventnumber}) + 1$.
- **$\kappa_\lambda$ Reweighting:** Exact quadratic interpolation for `HH` from `(weight_nom [kl=1], weight_kl0 [kl=0], weight_kl2 [kl=2])`.
- **Event Selection** (applied on the full jet list before padding/truncating to `max_jets=12`):
  - Exactly $2$ $b$-tagged jets and $2$ $\tau$-tagged (non-$b$) jets
  - $m_{bb\tau\tau} > 200\text{ GeV}$, $75 < m_{bb} < 150\text{ GeV}$, $50 < m_{\tau\tau} < 125\text{ GeV}$
- **Stage 1 Signal Contrast:** At $100\text{ fb}^{-1}$, SM $HH$ is ~12 events ($K=3$) against ~67,414 background events. Stage 1 either widens $\mu_{HH} \le 150$ (`--no-stage1-iw --stage1-mu-max 150`, optionally paired with `--stage1-clf-is` for defensive per-event importance sampling), or uses `--stage1-iw` with a 50/50 `HH`/background proposal at $\mu_{HH} \in [0, 10]$.
- **Finite-MC Regularization:** Stage 2/3 applies Poisson MC bootstrap (`--stage2-mc-bootstrap`, on by default) to marginalize finite-MC statistical variance cleanly.

---

## 3. Code Structure

- `run_pipeline.py` — CLI entrypoint (`--stage {all,prepare,stage1,stage2,stage3,eval}`, `--k-factor`, `--nuisances`)
- `run_benchmarks.py` — Reference/oracle posterior comparison (`rate_only`, `binned_2d`, optional `--with-nre-oracle`, and trained PAIRS; supports `--smoke`)
- `scan_embed_dim.py` — Embedding dimension $\ell$ sweep across seeds (supports `--smoke`)
- `check_llr_embedding.py` — Cheap Stage 1 sufficiency check: compares raw-event oracle $\ln(p_s/p_b)$ vs. linear/MLP probes on frozen $t_\omega(x)$
- `pairs_bbtautau/`
  - `config.py` — `PriorConfig`, `DataConfig`, `ModelConfig`, `TrainConfig`, `NuisanceConfig`, `PairsConfig`, device/seed helpers
  - `data.py` — CSV parsing, event selection, feature engineering, `.npz` caching, 4-way disjoint splitting
  - `physics.py` — quadratic $\kappa_\lambda$ reweighting, `UniformPrior2D`, `NuisanceModel`, `EventImportanceSampler` protocol, `ProcessSampler`
  - `models.py` — `PerEventEmbedder`, `ConditionalSplineFlow2D`, `PairsModel`
  - `stages.py` — Stage 1 training (with optional custom `importance_sampler`), Stage 2 embedding & Poisson aggregate caching, Stage 3 flow finetuning
  - `benchmarks.py` — `NominalClassifier`, `NominalClassifierImportanceSampler`, `BinnedClassifierNuisanceModel` (with Barlow–Beeston MC-stat), Rate-only baseline, Binned 2D Poisson likelihood, and $N=1$ NRE unbinned oracle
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
4. **Unconstrained Output Projection:** `Linear(128 -> l)` with **no** activation or softmax (`embed_dim=12` by default), satisfying Assumption A3 of PAIRS Theorem 1.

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

# Run unit and smoke tests
.venv/bin/pytest -v

# Run full Stage 1 -> Stage 2 -> Stage 3 -> Evaluation pipeline (default config)
.venv/bin/python run_pipeline.py --stage all

# Re-run only Stage 2 -> Stage 3 -> Evaluation (e.g. after changing Stage 3 settings)
.venv/bin/python run_pipeline.py --stage stage2 --stage3-epochs 120

# Current production run (norm nuisances, l=256, Stage 1 mu<=150 + NominalClassifier IS)
.venv/bin/python run_pipeline.py --stage all \
  --nuisances norm --k-factor 3.0 --embed-dim 256 \
  --no-stage1-iw --stage1-mu-max 150 --stage1-clf-is \
  --stage2-mc-bootstrap --device mps \
  --output-dir outputs/norm_k3_l256_mu150_clf_is

# Cheap Stage 1 embedding sufficiency check (~20s on MPS): raw oracle vs frozen t_omega(x) ln(p_s/p_b)
.venv/bin/python check_llr_embedding.py --device mps \
  --checkpoint outputs/checkpoints/stage1_best.pt --output-dir outputs
```

Outputs are written to `outputs/` (`stage1_best.pt`, `stage2_aggregates.pt`, `stage3_best.pt`, `metrics.json`, and diagnostic figures in `outputs/figs/`).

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
   - **Cheap 1-event LLR sufficiency check (`check_llr_embedding.py`):** Recommended diagnostic for every new run (~20s on MPS) — verifies that linear/MLP probes on frozen $t_\omega(x)$ recover the raw-event oracle $\ln(p_s/p_b)$ (baseline achieved `AUC = 0.941` vs. raw `0.950`, $r = 0.954$).
   - **Rate-only analytical baseline:** Compute the exact Poisson-count posterior $p(\theta \mid N)$ on the test set to quantify the pure kinematic gain from $\bar{T}$.
   - **Binned likelihood reference:** Evaluate exact binned Poisson posteriors (e.g. in $(m_{bb\tau\tau}, m_{bb})$ or a learned classifier score) on benchmark test points.
   - **Stat-only unbinned NRE / likelihood-ratio oracle:** Because events are conditionally independent given $\theta$ in the stat-only setting, an $N=1$ classifier/likelihood-ratio oracle gives a direct grid/MCMC reference for $\log p(X_N \mid \theta) = \log \mathrm{Pois}(N \mid \Lambda(\theta)) + \sum_{i=1}^N \log r(x_i \mid \theta)$ to test whether PAIRS converges to *the* true posterior and separate any PAIRS approximation gap from physics/MC limits.
2. **Embedding Dimension $\ell$ Scan**
   - Sweep `--embed-dim` $\ell \in \{2, 4, 8, 12, 16, 32, 64, 128\}$ across seeds and compare Stage 1 Val NLL, Stage 3 Test NLL, RMAE, and ACAUC to locate the sufficiency saturation threshold ($\ell \ge k$ in Theorem 1 / Corollary 2).
3. **MC Statistics, Signal Normalization, and Preselection (including 300 $\text{fb}^{-1}$ Target)**
   - **Expanded MC:** Rebuild the cache with the 2M+ `top` run (and expanded `DYbb` / `ZH` samples) to remove the finite-MC bottleneck ($L_{\text{eff, split}} \approx 28\text{--}35\text{ fb}^{-1}$), which currently causes early Stage 1 overfitting and forces Stage 3 MC-covariance broadening.
   - **MC requirements for $\mathcal{L} = 300\text{ fb}^{-1}$ checks** (target $L_{\text{eff, split}} \ge 5 \times 300 = 1{,}500\text{ fb}^{-1}$ in a 20% split $\implies L_{\text{eff, total}} \ge 7{,}500\text{ fb}^{-1}$):
     - `top` (currently `500k` $\to$ $L_{\text{eff}} = 137.3\text{ fb}^{-1}$): **~27M events** for $5\times L$ per split (minimum **~11M** for $2\times L$; the 2.5M combined sample gives $L_{\text{eff}} \approx 686\text{ fb}^{-1}$ total, $\approx 137\text{ fb}^{-1}$ per 20% split).
     - `DYbb` (currently `500k` $\to$ $L_{\text{eff}} = 138.6\text{ fb}^{-1}$): **~27M events** for $5\times L$ per split (minimum **~11M** for $2\times L$).
     - `ZH` (currently `4,659` $\to$ $L_{\text{eff}} = 395.0\text{ fb}^{-1}$): **~90k–100k events** for $5\times L$ per split.
     - `higgs` ($L_{\text{eff}} = 154{,}024\text{ fb}^{-1}$): **sufficient** — no additional MC needed.
     - `HH` (SM $L_{\text{eff}} = 658{,}020\text{ fb}^{-1}$, but $\kappa_\lambda = +10$ drops to $L_{\text{eff}} = 2{,}037\text{ fb}^{-1}$ at $\mu_{HH}=1$, i.e. $41\text{ fb}^{-1}$ per 20% split at $\mu_{HH}=10$): **2–4× more `HH-rw` events** (or an additional sample generated at $\kappa_\lambda = 5$) to suppress weight-spread variance ($w_{\text{CV}} = 4.7\text{--}6.5$ at $\kappa_\lambda \in \{5, 10\}$).
   - **NNLO+NNLL $HH$ $K$-factor & experimental benchmark:** Current `HH.csv` uses LO `loop_sm_hh` ($\sigma_{\text{SM}} \approx 0.76\text{ fb}$ vs. $\sim 2.27\text{ fb}$ at NNLO+NNLL), yielding $\mu_{HH}^{95\%} = 9.35$ at $\kappa_\lambda = 1$ vs. ATLAS `3.9` ($139\text{ fb}^{-1}$) and CMS `5.2` ($138\text{ fb}^{-1}$). Use `--k-factor 3.0` to benchmark truth-level stat-only sensitivity directly against Run 2 limits.
   - **Preselection:** Require $\ge 4$ jets with $\ge 2$ $b$-tagged and $\ge 2$ $\tau$-tagged jets as a preselection (currently enforced offline as exact $2b+2\tau$; moving a $\ge 4$-jet, $\ge 2b$, $\ge 2\tau$ preselection upstream into Rivet/CSV generation will keep CSVs compact where $S/B$ is negligible) and explore tighter kinematic/mass-window cuts to suppress the `top`/`DYbb` background (`16,429` events at $100\text{ fb}^{-1}$).
4. **Nuisance Parameters**
   - Enable set-level nuisance parameters $\psi$ (background normalizations, JES/JER) via `NuisanceModel` in [physics.py](pairs_bbtautau/physics.py).

