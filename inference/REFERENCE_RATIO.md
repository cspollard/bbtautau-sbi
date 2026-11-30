# Reference per-event density-ratio estimators

`pairs_bbtautau/reference_ratio.py` holds the per-event baseline that PAIRS is compared against: a
calibrated ensemble of multiclass classifiers, with estimators of ln s/b(x) and ln(1 + μ s/b)(x)
at any κλ and any background rates. `run_reference_ratio.py` trains, calibrates and validates it.
Tests are in `tests/test_reference_ratio.py`. Validation results are in
[findings/2026-11-30-reference-ratio.md](../findings/2026-11-30-reference-ratio.md).

## What it estimates

For one event x:

| quantity | definition |
|---|---|
| s(x; κλ) | Σ_j c_j(κλ) W_j f_j(x): expected HH event density at μ = 1 |
| b(x; ψ) | Σ_p ψ_p B_p b_p(x): expected background event density |
| ln s/b(x; κλ, ψ) | `RatioEstimator.log_s_over_b` |
| ln(1 + μ s/b)(x; κλ, ψ) | `RatioEstimator.log1p_mu_s_over_b` |
| ln p_s/p_b(x; κλ, ψ) | ln s/b − ln S(κλ)/B(ψ), `RatioEstimator.log_ps_over_pb` |
| ln Y_c f_c(x)/b(x; ψ) | every class against the background, `RatioEstimator.log_class_over_bkg` |

Here j runs over the HH weight columns (κλ = 1, 0, 2), f_j is the normalised HH density of
column j, W_j its yield (HH K-factor included), and c_j(κλ) the quadratic coefficients of
`physics.hh_reweight_coefficients`. b_p and B_p are the normalised density and yield of
background p (top, DYbb, ZH, higgs), and ψ_p is a rate multiplier (default 1).

ln(1 + μ s/b) is the per-event term of the extended likelihood ratio,
ln L(μ, κλ, ψ)/L(0, κλ, ψ) = −μ S(κλ) + Σ_i ln(1 + μ s/b(x_i; κλ, ψ)).
So the estimators give an unbinned likelihood in (μ, κλ, ψ) as well as binned or summed statistics.

## Method

- **One classifier, seven classes**: {HH@κλ=1, HH@κλ=0, HH@κλ=2, top, ZH, higgs, DYbb}, trained
  with equal class priors and each class drawn from its own normalised density.
  - Backgrounds are drawn by MC weight.
  - The three HH classes share HH events, drawn from the equal mixture (1/3) Σ_j f_j, with soft
    labels q_ij = (w_ij/W_j) / Σ_k (w_ik/W_k).
  - The cross-entropy minimiser is then p(c|x) = f_c(x) / Σ_c' f_c'(x), so every density ratio is a
    logit difference. The κλ basis is exact without splitting the HH sample, and the background
    composition can change (ψ) without retraining.
- **Network**: `PerEventEmbedder` (the PAIRS Stage 1 architecture, the same `ModelConfig`) with a
  seven-logit linear head. AdamW, warmup then cosine decay, gradient clipping, early stopping on
  validation cross-entropy.
- **Ensemble**: `--n-members` seeds, averaged in log-probability.
- **Calibration**: an affine map of the averaged log-probabilities, z = A logp + b, then softmax.
  `temp_bias` uses A = I/T; `matrix` uses a full A. It is fitted by weighted cross-entropy on the
  full calibration split (every event, with its MC weight). The mode with the lowest validation
  cross-entropy is kept.
- **Splits**:

  | split | use |
  |---|---|
  | `train_s1` | training (as PAIRS Stage 1) |
  | `val` | early stopping, choice of calibration mode |
  | `train_s3` | fitting the calibration (the split the binned fit takes its templates from) |
  | `test` | every validation check |

## Validation checks (`run_reference_ratio.py`, all on `test`)

1. **Cross-entropy** of every member, the ensemble and each calibration mode.
2. **Ratio closure.** In bins of the predicted ln s/b, compare the HH MC yield N with the
   background MC reweighted by the prediction, P = Σ_bkg w ŝ/b̂. A calibrated estimator has
   N/P = 1 in every bin. This is checked for the SM, for κλ ∈ {−3, 0, 2, 2.4, 5, 8}, and in
   quantile bins of the predicted ratio for each of the seven classes. Bins are merged from the top
   down until the background prediction P has a relative MC error √Σ(w r̂)² / Σ w r̂ ≤ 20%
   (`--closure-max-bkg-rel-err`), so no bin's N/P rests on a handful of background events.
   The binned classifier fit uses the same requirement on its nominal background template
   (`BinnedClassifierNuisanceModel(max_bkg_mc_rel_err=0.2)`, `--max-bkg-mc-rel-err` in the scripts).
3. **Spectrum closure.** HH m_bbtt and m_bb spectra against the background reweighted by ŝ/b̂.
4. **Sum rules.** Σ_bkg w ŝ/b̂ = S(κλ), and Σ_bkg w Y_c f̂_c/b̂ = Y_c for each class.
5. **Ensemble spread** of ln s/b, with each member put through the same calibration, as a function
   of ln s/b.
6. **Power.** Gaussian-limit Z of the linear statistic Σ_i ln(1 + ŝ/b̂(x_i)), which is
   ∫ s g / √(∫ b g²) with Poisson-bootstrap MC errors. It is computed at each κλ for three choices
   of ŝ/b̂: the κλ-matched reference, the SM reference, and the legacy binary `NominalClassifier`.
   It ranks per-event scores. Its absolute value is optimistic: the real null distribution of the
   sum is skewed by rare background events with large g.

Every comparison also reports the legacy single binary classifier (`NominalClassifier`, the
settings used by `run_z0_map.py`). Its logit plus ln S/B is its estimate of ln s/b.

**Limitation that cannot be removed.** Calibration can only be checked where there is background
MC. Above ln s/b ≈ 3–4 the test split has no background events, so N/P is undefined there. That
region holds a small but non-zero part of the HH yield, which the validation reports.

## Usage

```python
from pairs_bbtautau.reference_ratio import ReferenceRatioEnsemble

ens = ReferenceRatioEnsemble.load("outputs/reference_ratio/reference_ratio.pt", device)
logf = ens.log_f(pool.jet_features, pool.jet_mask, pool.evt_features, device)  # (n, 7), calibrated
est = ens.estimator
lsb = est.log_s_over_b(logf, kl=1.0, psi={"top": 1.2})       # ln s/b
l1p = est.log1p_mu_s_over_b(logf, mu=1.0, kl=5.0)              # ln(1 + mu s/b)
S, B = est.signal_yield(5.0), est.background_yield({"top": 1.2})

scorer = ens.scorer(kl=1.0)  # NominalClassifier drop-in: score_arrays(...) -> ln p_s/p_b
```

`scorer` can replace `NominalClassifier` in `BinnedClassifierNuisanceModel`. Score each split once
with `ens.score_split(split, device)` (member log-probabilities, (K, n, 7) per pool), then
`ens.combine(...)`. Every (κλ, ψ) after that is cheap numpy.

Scripts that train a legacy `NominalClassifier` (`run_z0_map.py`, `run_z0_comparison.py`,
`run_binned_classifier.py`, `run_probe_sufficiency.py`) take `--reference PATH`: the ensemble is loaded
and `ens.scorer(kl=1.0)` is used everywhere the classifier was (binned fit, `S_yield`, ladder rungs), no
classifier training; without it the legacy classifier is trained as before. The choice is made by
`benchmarks.get_nominal_scorer` and recorded as `classifier` in each script's output json.

```bash
uv run python run_z0_map.py --device mps --output-dir outputs/mu15_lr3 --reference outputs/reference_ratio/reference_ratio.pt
```

### Stage 1 importance sampling

`ReferenceRatioImportanceSampler` turns an ensemble into Stage 1 per-event importance scores:
p_s/p_b (`--stage1-is-score ratio`, default) or p_s/(p_s + p_b) (`posterior`), with s averaged over
the κλ prior and b over the rate prior. `ProcessSampler` draws each event from the defensive
mixture q = (1 − a) p + a p·score (`--stage1-is-mix a`, default 0.5) and weights it by p/q ≤ 1/(1 − a).
With the ratio score the tilted part draws background events with density p_s. The ensemble's
detector response must match the run's `--detector-smearing`.

`--stage1-is-mode` picks how the tilted part is built:
- `within` (default): every process, HH included, is tilted within itself; the share of HH slots stays at
  the true yields. With the ratio score this concentrates HH draws on the few most signal-like events
  (see [findings/2026-11-30-stage1-reference-is.md](../findings/2026-11-30-stage1-reference-is.md)).
- `split`: per slot, q = (1 − a) p + (a/2) HH(κλ) + (a/2) T, where HH(κλ) is the untilted HH sample at the
  set's κλ and T ∝ w · score over all background events together (so with `ratio`, T is the background MC
  reshaped to p_s). HH slots become frequent without concentrating on a few events. Weights stay ≤ 1/(1 − a);
  `--stage1-is-mix 0.667` gives equal thirds.

Scores share one global scale across pools, and Stage 1 prints the proposal's effective number of
distinct events per process (`[stage1 IS]` lines) before training.

#### What the sampler approximates

No sampler here is optimal. The p_s/p_b tilt rests on a chain of approximations, listed so that each one can be questioned.

1. **The exact optimum is not usable.**
   - With p/q weights, any q gives an unbiased loss.
   - The q that minimises gradient variance is q ∝ p · ‖∇_φ ℓ(x)‖, the per-event gradient norm of the Stage 1 loss.
   - That depends on φ and changes during training.
   - Building it from the model's own gradients, or from derivatives of q_φ, is self-reinforcing: events the model ignores are never drawn, so it never learns they matter.
2. **Proxy: physics information instead of gradient norm.**
   - An event matters for learning t(x) to the extent that it carries information about θ.
   - In the extended likelihood the per-event score is u(x; θ) = ∇_θ ln(μ s + b):
     - u_μ = s/(μ s + b);
     - u_κλ = μ ∂_κλ s/(μ s + b).
   - The event's Fisher contribution is u uᵀ.
   - Near θ₀, t(x) ∝ u(x; θ₀) is a sufficient summary. That is the target Stage 1 has to learn.
3. **Score-weighted proposal.**
   - q ∝ p · |u_μ| puts draws where the target t(x) varies.
   - Weighting by u uᵀ (the Fisher contribution) would concentrate draws more: on background-dominated events that gives q ∝ s²/b instead of s.
   - Split mode realises q ∝ p · |u_μ| in its two limits:
     - **Background-dominated events** (μ s ≪ b): u_μ ≈ s/b and p ≈ b, so q ∝ s. That is the background MC reshaped to p_s, the T component.
     - **Signal-dominated events** (μ s ≫ b): u_μ → 1/μ is constant, so q is untilted. That is the untilted HH(κλ) component.
   - The `within` mode breaks the second limit. It tilts HH by p_s/p_b, which is unbounded where u_μ saturates, so HH draws collapse onto about 100 events.
4. **Approximations currently made:**
   - only the μ score is used, at μ → 0 for the background tilt. The κλ score and the nuisance scores are ignored;
   - the score is averaged over the κλ and rate priors, not evaluated at each set's θ;
   - it is a per-event score, which ignores the rest of the set. That is reasonable for N = 2 sets, less so for large N;
   - the (1 − a) p component is defensive. It bounds the weights at 1/(1 − a) and keeps draws where u ≈ 0, where t(x) must still learn to be flat.

**Caveat from the runs** ([findings/2026-11-30-stage1-is-mix-and-split.md](../findings/2026-11-30-stage1-is-mix-and-split.md)):
- The weight applies per set: it is the product of the slot weights.
- With unbiased weights, oversampling HH in `split` mode gives HH-containing sets weight ≈ 3π_HH. The objective is unchanged and only the gradient noise moves, and the split run came out worse than 50/50 `within`.
- Spending more of the budget on informative sets needs a biased training distribution, not unbiased importance sampling.

**Superseded by thin mode** ([STAGE1_THINNING.md](STAGE1_THINNING.md), [findings/2026-11-30-stage1-thin.md](../findings/2026-11-30-stage1-thin.md)):
- `--stage1-is-mode thin` trains without weights on the thinned model λ(x | θ, ψ)·π(x), with π = (1 + r)/(1 + r/r_sat).
- The thinning does not depend on θ, so the per-event sufficient statistic is unchanged. Stage 3 removes the bias.
- It gave `lin_emb` 1.61, against 1.26 for 50/50 `within`. The weighted modes above remain for comparison.

A closer approximation would tilt each set by |u_μ| at that set's (μ, κλ), which is bounded by 1/μ, and add the κλ score. That needs per-set reference scores, which the current sampler avoids.

```bash
uv run python run_pipeline.py --stage stage1 --nuisances norm --k-factor 3.0 --embed-dim 256 --no-stage1-iw \
  --stage1-reference-is outputs/reference_ratio_p3_smeared_marginal/reference_ratio.pt --stage1-is-mode split --stage1-is-mix 0.667 \
  --detector-smearing --stage1-n2-frac 0.95 --stage1-mu-max 15 --device mps --output-dir outputs/<run>
```

## Reproduce

```bash
cd inference
uv run python run_reference_ratio.py --device mps --config-dir outputs/mu15_lr3 --out-dir outputs/reference_ratio
```

Each step resumes from what is already in `--out-dir`. Peak RSS is about 6 GB.

### Detector response

The MC jets are particle level. `--detector-smearing` builds the splits with
`DataConfig.detector_smearing = True`: every event's visible jet and tau-jet 3-momenta are scaled
once by the fixed Gaussian response `features.DetectorResponse` (σ/pT = N/pT ⊕ S/√pT ⊕ C; jets
N = 3 GeV, S = 0.8, C = 0.05; tau jets N = 0, S = 0.6, C = 0.04), before splitting. It is not a
nuisance; with `--shape-marginal` the JES/TES/JER prior acts on top of the smeared events. The
response is stored in the ensemble's featurizer, so the ensemble refuses to score pools built
without it: consumers must build their splits with the same `detector_smearing` setting.
`plot_reference_calibration.py --ensembles DIR...` plots SM closure, sum rules and member spread
for ensembles sharing one response.

```bash
uv run python run_reference_ratio.py --device mps --detector-smearing --out-dir outputs/reference_ratio_p3_smeared_nominal
uv run python run_reference_ratio.py --device mps --detector-smearing --shape-marginal --out-dir outputs/reference_ratio_p3_smeared_marginal
uv run python plot_reference_calibration.py --ensembles outputs/reference_ratio_p3_smeared_nominal outputs/reference_ratio_p3_smeared_marginal --out outputs/reference_calibration_smeared
```
