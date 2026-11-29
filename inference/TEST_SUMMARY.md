# PAIRS `bbtautau` Test Summary (`norm_k3_l256_mu150_info`)

Short summary of the exact configuration, sampling, and informativeness weighting used in the current benchmark runs.

## 1. Physics & Data Setup
- **Signal & Luminosity:** `hh_k_factor = 3.0`, `lumi = 100 fb^-1` (`100,000 pb^-1`), target prior `mu_HH in [0, 10]`, `kappa_lambda in [-5, 10]`.
- **Nuisances (`mode = "norm"`):** Log-normal rate multipliers (`top: 0.5`, `DYbb: 0.5`, `ZH: 0.5`, `higgs: 0.2`, `HH: 0.06`); no JES/TES/JER shape nuisances active.
- **Event Splits (`split_seed = 42`):** `35%` Stage 1 (`train_s1`), `25%` Stage 3 (`train_s3`), `20%` `val`, `20%` `test` (from the updated full MC cache: `1,262,857` `top`, `857,521` `DYbb`, `79,113` `HH`, `28,024` `higgs`, `14,157` `ZH`).

## 2. Stage 1: Per-Event Embedder (`embed_dim = 256`)
- **Schedule:** `20` epochs × `400` batches/epoch × `512` sets/batch (`~11.8 min` on `mps`).
- **Sampling (`stage1_importance_weighted = false`):**
  - **No importance weighting (`iw_t = None`, all sets weight `1.0`).**
  - Each set draws `N in {1, 2}` events directly from `train_s1` at `theta ~ Uniform([0, 150] × [-5, 10])` (widened `stage1_mu_max = 150.0` so small sets still contain signal events) and `psi ~ norm` nuisance prior.
- **Informativeness Weighting (`stage1_info_weighting = true`):**
  - Ramps in smoothly around Epoch `1.0` (`ramp_epochs = 1.0`, `ramp_tau = 0.25`) via sigmoid `alpha`.
  - For each set in the batch, evaluates the frozen-`t_bar` flow log-prob across a `3 × 3` probe grid (`stage1_info_probe_grid = 3`), takes the standard deviation across probe points (`S`), normalizes by an EMA mean, and sets `w_info = (1 - alpha) + alpha * (floor + (1 - floor) * (S / EMA)^1.0)` with `floor = 0.2`.
  - This up-weights signal-like / parameter-sensitive `N in {1, 2}` sets and down-weights pure-bulk background sets down to `0.2` once the flow has warmed up.

## 3. Stage 2: Cached Dataset Aggregates
- Embeds all events once with the frozen Stage 1 `t_omega(x)` (`256`-dim) and builds Poisson-drawn full datasets on the **target prior** `mu_HH in [0, 10]`, `kappa_lambda in [-5, 10]` with `norm` nuisances:
  - `20,000` `train` sets (from `train_s3`, with `stage2_mc_bootstrap = true` to include MC-stat fluctuations)
  - `4,000` `val` sets (from `val`, no MC bootstrap)
  - `2,000` `test` sets (from `test`, no MC bootstrap)

## 4. Stage 3: Dataset-Level Flow Head (`q(theta | t_bar, log N)`)
Trained up to `80` epochs (`batch_size = 256`, `lr = 4e-4`, `patience = 15`) with `embedder` frozen and `stage3_reinit_head = true`:
- **`norm_k3_l256_mu150_info` (Gaussian base):** `4` coupling layers × `10` spline bins (`64` hidden), `stage3_on_the_fly = true` (`80` fresh Stage 3 batches/epoch from `train_s3` with MC bootstrap).
- **`norm_k3_l256_mu150_unif` (Uniform base):** Same `4 × 10` head with `Uniform(-1, 1)^2` base, `tail_bound = 1.0`, and learned boundary derivatives (`out_dim = 3*K + 1`), trained on the `20,000` cached Stage 2 sets.
- **`norm_k3_l256_mu150_unif_exp` (Expressive Uniform base):** Same `Uniform(-1, 1)^2` setup scaled to `8` coupling layers × `16` bins (`128` hidden, `2` residual blocks).

## 5. Statistical Evaluation & $Z_0$ Calibration
- **95% CL upper limits (`kl = 1`):** `95%` quantile of the 1D conditional posterior $p(\mu \mid \kappa_\lambda = 1, \text{data})$ on $\mu \in [0, 10]$.
- **Calibrated discovery significance ($Z_0^{\text{cal}}$):** Computes $q_0 = \max(2(\ln p_{\max} - \ln p(0)), 0)$ on `1,000` prior-sampled `bkg(mu=0)` null toys, converts observed $q_0$ to an empirical null $p_0$, and maps $Z_0^{\text{cal}} = \Phi^{-1}(1 - p_0)$ (`metrics.py`: `compute_mu_upper_limits_and_q0`, `calibrate_discovery_significance`).
