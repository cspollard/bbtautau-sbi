# PAIRS vs an SM-trained S-vs-B classifier: κλ intervals and discovery

Status: working note, updated 2026-12-14. Run: `inference/outputs/mu15_lr3` (PAIRS; legacy inputs, no smearing, rate nuisances) unless stated; code in `inference/` (script table in `inference/README.md`). `outputs/` is git-ignored; all figures used here (PNG + PDF) are in [`figures/PAIRSvsClassifier/`](figures/PAIRSvsClassifier/) and are tracked.
Compared methods: **baseline** = an S-vs-B classifier trained once at κλ = 1 and nominal nuisances (the standard HEP ingredient), used as a binned template fit; **PAIRS** = embedder + flow head trained over κλ and the nuisance prior.

## 1. Headline

**PAIRS gives about 1.5× shorter coverage-matched 68% κλ intervals at μ = 1 than a binned template fit on an SM-trained classifier with nuisances profiled (1.5× with the nuisances known and 1.5–1.7× under a prior-predictive calibration; individual baseline classifiers range 1.3–1.7×; two independent PAIRS trainings and MC pool splits), and up to 2.5× under a worst-case (supremum) calibration.** The primary question is the self-coupling κλ, with HH production taken as present; SM discovery (Z0 1.9 vs 1.8, no gain) is secondary and not the target.

![grant figure](figures/PAIRSvsClassifier/kl_grant_matched.png)
*Grant figure ([PDF](figures/PAIRSvsClassifier/kl_grant_matched.pdf)). Coverage-matched 68% κλ interval length vs true κλ ∈ [−1, 6] (μ = 1) for PAIRS and an SM-trained, nuisance-profiled S-vs-B classifier fit, with rates nominal and DYbb +30%. The only uncertainties are the rate normalisations and MC statistics (§4.7): the baseline is a Barlow–Beeston profiled fit on 7 bins (background MC error ≤ 10%, chosen by `run_kl_bin_scan.py` on the TEST pool), and the toys for both statistics carry the rate nuisances plus a per-group Poisson bootstrap of the toy pool. Both are toy-based Neyman-belt intervals calibrated at the panel's rate setting, with the belt level set so mean validation coverage is 0.68 for each. Lines are ensemble means: baseline = mean of 5 classifier seeds; PAIRS = mean of 5 flow heads on the same embedder (the original plus seeds 124–127); bands are the min–max ("network variations"; the PAIRS band measures head initialisation and Stage-2 cache noise, not embedder variance; first pool; 400 calibration / 300 validation toys per point). Mean length over κλ ∈ [−1, 6] (PAIRS / baseline, ratio): nominal 3.01 / 4.63 (1.54×), DYbb +30% 3.17 / 4.95 (1.56×). Superseded setups (plain-Poisson baseline, 7–8 bins at the 20% cap, held-out toys without bootstrap, κλ ∈ [−3, 3]; ratios 1.5–1.8×) are in the tables of §§1–4.6; the κλ ∈ [−1, 6] range with that older baseline gave 2.83 / 4.49 (1.6×) nominal and 2.91 / 4.99 (1.7×) DYbb +30%. `run_kl_matched.py --modes "nominal,DY+30%" --kl-true=-1,0,1,2,3,4,5,6 --tag _bb10 --clf-seed 1..5` (baseline) and the same per head output dir (PAIRS) → `make_kl_grant_figure_matched.py`.*

![summary](figures/PAIRSvsClassifier/kl_summary.png)
*Summary figure ([PDF](figures/PAIRSvsClassifier/kl_summary.pdf)). Left: mean 68% κλ belt length vs true κλ (μ = 1), PAIRS vs the profiled baseline, nominal rates and supremum over the 3×3 rate grid (first pool, baseline classifier seed 1; PAIRS belts not coverage-corrected, so use the right panel for ratios). Right: coverage-matched length ratio (profiled baseline / PAIRS), bars = replicate with 5 baseline classifiers, dashes = first pool: 68% 1.49 ± 0.13 / 1.53 ± 0.13 (nominal ψ / prior-predictive), 95% 1.39 ± 0.05 / 1.56 ± 0.08.*

Mean length of the calibrated 68% κλ interval over true κλ ∈ {−3,…,3} (same toys, same Neyman belt for all statistics; 400 calibration / 300 validation toys per point):

| calibration | PAIRS | baseline, profiled | ratio | baseline, marginalised |
|---|---|---|---|---|
| nuisances known (nominal ψ), own belt | 1.66 | 2.68 | 1.6× | 3.04 |
| prior-predictive (ψ from its prior) | 1.93 | 3.79 | 2.0× | 5.02 |
| supremum over a ±1σ top/DYbb box | 2.02 | 5.08 | 2.5× | 5.49 |
| **coverage-matched** (both at 0.68 on the VAL pool): nominal ψ / prior-predictive | 1.84 / 2.06 | 2.79 / 3.47 | **1.5× / 1.7×** | 3.00 / 4.78 |
| coverage-matched, 95%: nominal ψ / prior-predictive | 3.85 / 4.28 | 6.31 / 7.95 | **1.6× / 1.9×** | 6.45 / 9.79 |
| *replicate* (new PAIRS seed 124, new pool split 43), 68%, 5 baseline classifiers (mean ± sd): nominal ψ / prior-predictive | 1.82 / 1.98 | 2.71±0.26 / 3.03±0.29 | **1.5× / 1.5×** (per-classifier 1.26–1.63 / 1.30–1.68) | 2.96±0.20 / 4.10±0.47 |
| *replicate*, 95%: nominal ψ / prior-predictive | 4.34 / 4.46 | 6.01±0.24 / 6.98±0.39 | **1.4× / 1.6×** (1.30–1.45 / 1.45–1.70) | 5.69±0.51 / 8.69±1.35 |

**Quote:** "about 1.5×" (coverage-matched, profiled baseline; individual classifiers 1.3–1.7×, 1.3–2.5× including the supremum calibration). The PAIRS matched lengths agree between the two trainings (1.84 vs 1.82 nominal, 2.06 vs 1.98 prior-predictive). The first PAIRS model covered 0.64 at nominal 0.68 on its VAL pool; the replicate does not (it needs belt level 0.58, i.e. over-covers), so that deficit was pool noise. Baseline-classifier seed spread on the replicate pool is ≈ 10% (sd/mean, profiled), larger than the ≈ 6% on the first pool; the first replicate classifier (seed 1) was the low outlier, the other four give 1.5–1.7×.

**Why it is expected**
- **κλ information.** The baseline's 1D SM-trained score has no κλ-shape information. PAIRS is trained over κλ ∈ [−5, 10]. The gain is absent at the SM and grows with |κλ − 1| (§4.4). Evidence: the SM score ranks signal wrongly away from κλ = 1 (per-bin actual/implied signal fraction 0.73–1.25 at the SM, ≈ 0.4 at κλ = 3, 7.3 → 1.2 across bins at κλ = −2); the baseline's posteriors are often two-humped (κλ ≈ 0–1 and ≈ 6–7 give similar yields) while PAIRS's are mostly single-peaked (figure 2).
- **Nuisance robustness.** PAIRS is trained over the nuisance prior and its statistic is nearly independent of the rates: going from the own belt to the supremum belt costs it +15% (1.75 → 2.02), the profiled baseline +60% (3.17 → 5.08). Coverage of the prior-predictive belt across nine ψ points is 0.64–0.72 for PAIRS and 0.56–0.82 for the profiled baseline.

- **Attribution (§4.5, one training each).** Nuisances off: PAIRS keeps its nominal-rate κλ gain (68% length 2.36 vs profiled baseline 2.79 vs full PAIRS 1.84) but fails as soon as rates are shifted (prior-predictive length 11.3 vs 2.06 full; false-positive rate 100% at top +2σ). So the robustness to rates comes from training over the nuisance prior. κλ removed from the model (true μ-only posterior, A′): PAIRS no longer beats the baseline. It matches it at the SM (Z0 1.40 vs 1.54 nominal, 1.14 vs 0.87 prior-predictive) and is 10–30% below it at μ ≥ 2 (Z0 3.17 vs 4.58 at μ = 3; μ95 1.9 vs 1.45), so the gain is the κλ information from training over κλ, not a generic advantage of the learned statistic. The earlier narrow-window run A (Z0 0.58) was an artefact of that construction (§4.5).

![attribution](figures/PAIRSvsClassifier/attribution.png)
*Attribution ([PDF](figures/PAIRSvsClassifier/attribution.pdf)). Left: median Z0 at κλ = 1 (full PAIRS = mean of 5 heads, error bars min–max) for the baseline, full PAIRS, PAIRS with κλ removed from the model (A′) and the narrow-window run A. Right: coverage-matched 68% κλ length for full PAIRS (5 heads, min–max), PAIRS trained without nuisances (B, one training) and the profiled baseline.*

**What was ruled out as the cause of the gap** (so it is not a baseline-quality artefact)
- *Classifier training / seed:* 10 classifiers (5 seeds × 2 recipes) on identical toys: seed spread ≈ 6% in length; a longer, better-validated recipe changes the 68% length by ≤ 10% and the classifier overfits the 27.7k-event HH pool after ≈ 4,000 steps, so the 40× budget difference to PAIRS is not usable (§4.1).
- *Binning:* 5–50 requested bins give the same length (4.4–5.6 for the marginalised fit vs PAIRS 1.9).
- *Marginalised vs profiled nuisances:* measured (§4.2). The earlier 2.0–3.3× (nominal, ttbar +30%, DYbb +30%) used the marginalised baseline; against the profiled one the ratio is 1.6–2.5×.
- *Leakage:* none apparent; embedder and classifier both train on `train_s1`, templates and Stage 3 on `train_s3`, belts on `test`, validation on `val`.

**Caveats to quote with it:** two PAIRS models / MC pool pairs (PAIRS-side spread from only two trainings); the first-pool baseline is one classifier per matched comparison; rate nuisances only (no JES/TES); the profiled fit is plain Poisson (no template MC-stat term), slightly optimistic for the baseline; the supremum covers a ±1σ box in top and DYbb only; μ = 1 (the cross section then fixes the yield at each κλ), |κλ| ≤ 3; the gain is in κλ intervals, not in SM discovery.

## 2. The two setups

Shared: selected 2b2τ events at 100 fb⁻¹, HH K-factor 3, `legacy` inputs (11 per-jet features + 16 event invariants, ≤ 12 jets), no augmentation. Cached MC: HH 79,113 events (3 κλ weight columns: 1, 0, 2), top 1,262,857, DYbb 857,521, higgs 28,024, ZH 14,157; S/B ≈ 5×10⁻⁴. Disjoint pools (`split_seed` 42): `train_s1` 35%, `train_s3` 25%, `val` 20%, `test` 20%. Both methods use the same `PerEventEmbedder` (embed_dim 256, 2 jet Set-Transformer layers of width 64, 2 event residual blocks of width 128) and are trained on `train_s1` and early-stopped on `val`; the binned templates and the PAIRS Stage 3 aggregates come from `train_s3`.

| | Baseline (SM-trained classifier) | PAIRS (`mu15_lr3`) |
|---|---|---|
| Code | `train_nominal_classifier` (`benchmarks.py`) via `get_nominal_scorer`; fit: `BinnedClassifierNuisanceModel` | `train_stage1` / `run_stage2` / `train_stage3` (`stages.py`), `PairsModel` (`models.py`); `run_pipeline.py --stage all` |
| Target | Per-event binary HH(κλ = 1) vs background; logit ≈ ln p_s/p_b | Posterior of θ = (μ, κλ) from a set of events (flow NLL) |
| Training θ | κλ = 1 only, nominal rates | κλ ∈ [−5, 10] uniform, μ ≤ 15 (Stage 1; target prior μ ≤ 10), log-normal rate nuisances ψ per set (σ: top 0.5, DYbb 0.5, ZH 0.5, higgs 0.2, HH 0.06) |
| Per-step sample | 512 events (item 1 `long`: 2048), 50% HH | 2048 sets, 95% with N = 2 events; Stage 1 per-event defensive IS from a separate SM classifier (mix 0.5, weights ≤ 2) |
| Optimiser | AdamW lr 5e-4, wd 5e-4, cosine, clip 1 | Stage 1 as left (5% warmup); Stage 3 AdamW lr 1.2e-3, wd 0.02, patience 15, on-the-fly sets, MC-weight bootstrap |
| Budget | `short`: ≤ 4,500 steps, ≤ 2.3×10⁶ events; `long`: early-stops at ≈ 4,000 steps | Stage 1: 120 epochs × 200 × 2048 sets ≈ 9.3×10⁷ events (24,000 steps) |
| Downstream | 1D score ln(1 + (S/B) p_s/p_b) → 8 bins (≥ 0.5 expected events, ≤ 20% bkg-MC error); Poisson (+ Gamma-Poisson MC-stat for `marg`); templates recomputed per κλ by exact quadratic reweighting | mean embedding T̄ (256) + N → conditional spline flow (4 RQ coupling transforms, hidden 64, 10 bins) posterior on a (μ, κλ) grid |
| Nuisances in the fit | `marg`: marginalised over 256 prior draws; `prof`: profiled with log-normal constraints (`pairs_bbtautau/profile_fit.py`) | marginalised by construction (trained over ψ) |

## 3. Interval construction (frequentist reading of PAIRS)

PAIRS outputs a Bayesian posterior (flat prior). It is turned into a confidence set by using it as a **test statistic** and calibrating with toys (Neyman belt): for each toy compute the statistic at each κλ (PAIRS and `marg`: HPD level of the posterior; `prof`: profile likelihood ratio), take its quantile at the true κλ over calibration toys (the `test` pool), and keep {κλ : statistic ≤ threshold(κλ)}. Coverage then comes from the toys, not from the flow being a correct posterior; a poor flow gives longer intervals, not wrong coverage. The same construction is applied to the baseline (Wilks is not assumed: low counts, κλ yield degeneracy). Validation toys come from the `val` pool.

For nuisances ψ (unknown rates) there are three calibrations: *own* (ψ known; exact only if the truth is at that ψ), *prior-predictive* (ψ drawn from its prior; coverage averaged over the prior, a hybrid), and *supremum over a ψ grid* (most conservative threshold over a 3 × 3 grid of top and DYbb rates ×exp(±σ), others nominal; covers every grid point, the standard frequentist treatment). To profile ψ inside PAIRS one would train the head on (μ, κλ, ψ); not implemented.

## 4. Evidence

### 4.1 Baseline strength and seed spread (item 1: `run_kl_baseline_seeds.py`)

10 classifiers, nominal nuisances, identical toys for PAIRS and all classifiers. `short` = the recipe used so far (30 × 150 × 512, patience 10, 4096-event validation batch; ran all 30 epochs). `long` = up to 60 × 200 × 2048, patience 8, 32,768-event validation batch; it early-stopped at epoch 18–21 (best epoch 10–13), best validation BCE 0.209–0.215 (short: 0.208–0.239).

| statistic | 68% length | 68% cov | 95% length | 95% cov | ratio to PAIRS (68% / 95%) |
|---|---|---|---|---|---|
| PAIRS | 1.73 | 0.64 (min 0.59) | 3.61 | 0.92 | 1 |
| `marg`, short, 5 seeds | 3.57 ± 0.22 | 0.65 | 6.30 ± 0.35 | 0.92 | 2.06 / 1.74 |
| `marg`, long, 5 seeds | 3.13 ± 0.18 | 0.68 | 6.27 ± 0.23 | 0.94 | 1.81 / 1.74 |
| `nom` (nominal templates), long | 3.46 ± 0.38 | 0.70 | 6.30 ± 0.35 | 0.95 | 2.00 / 1.75 |

The best baseline (`marg` long, 2.96) is still 1.7× PAIRS at 68%; the short → long gain for `marg` (3.57 → 3.13) is about 2σ of seed noise and absent for `nom` and at 95%. Coverage per point ≈ ±0.03 (300 toys).

### 4.2 Profiled baseline and supremum belts (item 2: `run_kl_profile_sup.py`)

One classifier (`long_s1`, 7 bins), 400 / 300 toys per (ψ, true κλ), identical toys for the three statistics. Mean 68% length (mean coverage):

| belt → applied to | PAIRS | `marg` | `prof` | `prof` / PAIRS |
|---|---|---|---|---|
| own, nominal ψ | 1.66 (0.63) | 3.04 (0.64) | 2.68 (0.67) | 1.6 |
| own, mean over the 9 grid ψ | 1.75 (0.64) | 3.89 (0.70) | 3.17 (0.68) | 1.8 |
| prior belt, prior-predictive toys | 1.93 (0.67) | 5.02 (0.70) | 3.79 (0.69) | 2.0 |
| prior belt, mean over the 9 grid ψ | 1.94 (0.68) | 5.43 (0.83) | 3.86 (0.72) | 2.0 |
| supremum belt, mean over the 9 grid ψ | 2.02 (0.69) | 5.49 (0.81) | 5.08 (0.83) | 2.5 |

95%: own nominal 3.54 / 6.29 / 6.29; supremum 4.16 / 8.55 / 8.28 (`prof` / PAIRS 2.0). Profiling shortens the baseline noticeably relative to marginalising; PAIRS's statistic is close to pivotal in ψ and the baseline's is not (§1).

### 4.3 Coverage-matched lengths (item 3a: `run_kl_matched.py`)

The belt level is scanned (0.50–0.99) and the mean VAL-pool coverage over true κλ is inverted so every statistic is compared at coverage exactly 0.68 / 0.95. PAIRS needs level 0.71–0.72 to reach 0.68 (baselines 0.69–0.73). Results are the last two rows of the headline table; they lower the ratio by ≈ 5% at nominal ψ and ≈ 15% under the prior-predictive calibration. The supremum ratio (2.5×) is a conservative envelope and was not matched.

**Replicate (item 3b).** `run_pipeline.py --config-json … --split-seed 43 --seed 124` into `outputs/mu15_lr3_rep43` (61 min), held-out ACAUC 0.005; `run_kl_matched.py --output-dir outputs/mu15_lr3_rep43` (long classifier seed 1, 8 bins; 10 min). Matched lengths at 0.68 (nominal ψ / prior-predictive): PAIRS 1.82 / 1.98; baseline classifier seed 1 profiled 2.30 / 2.57 (1.26× / 1.30×); with seeds 1–5 (`run_kl_matched.py --clf-seed N`, `kl_matched_s<N>.json`) profiled 2.71±0.26 / 3.03±0.29 (1.49× / 1.53×), marginalised 2.96±0.20 / 4.10±0.47. At 0.95: PAIRS 4.34 / 4.46, profiled 6.01±0.24 / 6.98±0.39 (1.39× / 1.56×). PAIRS needs belt level 0.57–0.58 (68%), 0.92–0.93 (95%). Table in §1.

### 4.3a PAIRS head spread (extra flow heads on the same embedder)

Stage 2 + 3 were retrained four more times from the same `stage1_best.pt` (seeds 124–127, `run_pipeline.py --stage from_stage2 --seed N`, fresh flow head each, same pools, same 5 baseline classifiers; peak RSS 4.3 GB, one job at a time). The spread therefore measures head initialisation, Stage-2 cache and sampling noise only, not embedder training variance (that needs full retrainings; two exist).

| metric (68%, first pool) | original | seeds 124 / 125 / 126 / 127 | mean ± sd of 5 |
|---|---|---|---|
| matched length, nominal ψ | 1.84 | 1.87 / 1.96 / 1.89 / 1.90 | 1.89 ± 0.04 |
| matched length, prior-predictive | 2.06 | 2.07 / 2.14 / 2.05 / 2.05 | 2.07 ± 0.04 |
| ttbar +30% / DYbb +30% | 2.01 / 2.00 | 1.97–2.07 / 2.00–2.06 | 2.01 / 2.03 |
| median Z0 at SM / μ = 2 / μ = 3 (κλ = 1, nominal ψ) | – | SM 1.89–1.91; μ = 2 3.66–3.87; μ = 3 4.11–4.73 | 1.90 / 3.79 / 4.48 (mean of 4 new heads) |

The head spread (≈ 2%) is much smaller than the baseline-classifier spread (≈ 6–10%) at the κλ intervals, so the 1.5× ratio is dominated by baseline-realisation noise; the large-μ Z0 is noisier (±10%). Ratios with the 5-head mean: 1.53 (nominal), 1.46 (ttbar +30%), 1.79 (DYbb +30%).

### 4.4 Discovery and μ (`run_z0_map.py`, same run, baseline-classifier seed 321)

Median calibrated Z0, naive null at the true nuisances; the baseline here is the earlier (short-recipe) classifier:

| true point | PAIRS | `binned_nom` | `binned_marg` |
|---|---|---|---|
| μ=1, κλ=1 (SM) | 1.88 | 1.80 | 1.38 |
| μ=1, κλ=0 | 3.65 | 2.84 | 2.29 |
| μ=1, κλ=−1 | 4.68 | 4.21 | 3.11 |
| μ=1, κλ=8 | 4.76 | 3.63 | 1.75 |
| μ=1, κλ=−3 | 5.23 | 7.44 | 5.44 |

PAIRS q0 saturates near 20 (≈ 4.5σ), which understates it at κλ = −3 and at large μ. With the prior-predictive null the SM Z0 is 1.74 for PAIRS against 0.43 (`marg`) and −0.13 (`nom`). The SM-point difference of ±0.3 is within classifier-realisation noise ([s-yield-vs-binned](2026-11-29-s-yield-vs-binned.md)); the per-event reference ensemble reaches 2.7–2.9 at the SM, above PAIRS.

### 4.5 Attribution ablation (item 4: `abl_klfixed`, `abl_nonuis`, `abl_mu_only`)

Two retrainings of `mu15_lr3` (seed 123, split 42, `run_pipeline.py --config-json … --override …`; one training each). **A**: κλ *kept in θ* but its prior range shrunk from [−5, 10] to [0.99, 1.01] (`--override prior.kl_min=0.99 --override prior.kl_max=1.01`), so training sets are simulated at κλ ≈ 1 and the flow still outputs a 2D posterior whose κλ direction is a 0.02-wide, information-free window (not a true μ-only model; nuisances still trained); its baseline in `run_z0_map.py` is the κλ-marginalisation over the same narrow window. **B**: `nuisance.mode = stat_only` (κλ trained, no rates), evaluated on toys with the full rate nuisances (`--nuis-config`).

Median calibrated Z0 (nominal-rate calibration) and, in brackets, prior-predictive calibration:

| true point | full PAIRS | A: κλ fixed | B: no nuisances | baseline (full prior / narrow window) |
|---|---|---|---|---|
| SM (μ=1, κλ=1) | 1.88 (1.74) | 0.58 (0.38) | 1.90 (−0.87) | 1.38 / 1.46 |
| κλ = −3 | 5.23 (4.63) | 2.67 (2.15) | 4.99 (−0.49) | 5.44 / 5.53 |
| κλ = 5 | 1.16 (1.03) | 0.28 (0.09) | 1.19 (−0.97) | 0.54 / 0.54 |
| μ = 3, κλ = 1 | 5.08 (4.50) | 1.77 (1.42) | 4.49 (−0.56) | 4.10 / 4.31 |
| SM, top +2σ shift, naive null: Z0 / false-positive rate | 1.59 / 0.02 | 0.24 / 0.02 | 6.23 / **1.00** | 1.02 / – |

Coverage-matched 68% κλ interval length (B only; A cannot give κλ intervals; same pool as the first-model rows, baseline classifier seed 1):

| calibration | full PAIRS | B: no nuisances | baseline, profiled |
|---|---|---|---|
| nominal ψ | 1.84 | 2.36 | 2.79 |
| prior-predictive | 2.06 | 11.33 | 3.47 |

Reading: (i) with rates known the κλ-trained PAIRS without nuisance training still beats the baseline (1.2×), but with the nuisance-trained model 1.5×; (ii) without nuisance training it collapses under prior-predictive rates (3× worse than the baseline), i.e. amortising over the nuisance prior is what buys robustness; (iii) the narrow-window run A is below the baseline at every point, but that was the construction; the true μ-only model A′ (below) matches the baseline at the SM and is below it at larger μ, so the κλ gain comes from training over κλ. B's Z0 at nominal rates is equal to full PAIRS (1.90 vs 1.88): the nominal-rate Z0 advantage at κλ ≠ 1 does not need nuisance training.

**A′ (true μ-only model, `abl_mu_only`).** κλ removed from θ: `model.theta_dims = 1` (`ConditionalSplineFlow1D`, a flow over μ only), events simulated at κλ = 1 ± 10⁻⁴, otherwise identical to `mu15_lr3` (seed 123, split 42, rate nuisances trained; one training). Median Z0, nominal-rate calibration (prior-predictive in brackets), with the baseline template at κλ = 1 (rate-marginalised `binned_marg` / nominal-rate `binned_nom`):

| true point | full PAIRS | A (narrow window) | A′ (μ only) | baseline `marg` / `nom` |
|---|---|---|---|---|
| SM (μ=1, κλ=1) | 1.88 (1.74) | 0.58 (0.38) | 1.40 (1.14) | 1.54 (0.87) / 1.81 |
| μ = 3, κλ = 1 | 5.08 (4.50) | 1.77 (1.42) | 3.17 (3.25) | 4.58 (2.14) / 5.30 |
| μ = 1.5, κλ = 1 | 2.89 | 0.90 | 2.00 | 2.14 / – |
| SM, top +2σ, naive null: Z0 / false-positive rate | 1.59 / 0.02 | 0.24 / 0.02 | 1.50 / 0.04 | 0.29 / 0.00 (`marg`), 25.7 / 1.00 (`nom`) |

μ at κλ = 1 (nominal ψ): 68% interval width at μ = 1 is 1.63 for A′ against 1.33 for the baseline (coverage 0.79 vs 0.72, so A′ over-covers and is not coverage-matched); median expected 95% upper limit under the null is 1.92 (A′) vs 1.45 (`marg`) / 1.35 (`nom`) (full PAIRS 2.90, A 3.98). With rate shifts, A′ keeps its robustness (false-positive 4% vs 100% for `nom`), as full PAIRS does.

Reading of A′: with κλ not a parameter, PAIRS matches the SM-trained classifier at the SM (Z0 1.40 vs 1.54; above it under prior-predictive rates because of the nuisance training) but is 10–30% below it at μ ≥ 2 (Z0 2.71 vs 3.34 at μ = 2, 3.17 vs 4.58 at μ = 3, baseline from the same run) and its μ95 is about 30% looser. One training, judged within tolerance, but the direction is consistently below, so there is no hidden advantage from the learned statistic on the μ question; the full model's gain at μ > 1 and κλ = 1 (Z0 5.08 at μ = 3) comes with κλ in θ. It does not retain the advantage seen when κλ is a parameter. A was a poor construction (a 0.02-wide window the flow cannot localise inside, which hurts μ too): its Z0 0.58 was below parity, A′ at 1.40 is not.

### 4.6 How tightly do the data constrain the rate nuisances ψ? (route 2, from the (μ, κλ) posteriors alone)

`run_psi_fisher_route2.py` (outputs `outputs/psi_fisher_route2/psi_fisher_route2.json`, log `outputs/psi_fisher_route2.log`). No ψ-posterior is available, so the ψ-information is inferred in the direction θ = (μ, κλ) can see, in the Gaussian/Fisher picture. Two PAIRS runs on the same VAL-pool toys: `abl_nonuis` (trained at nominal ψ; "fixed", toys at nominal ψ) and `mu15_lr3` (trained over the ψ prior; "marg", toys with ψ drawn from the prior). Per true point, 200 toy sets per setting; for every toy the (μ, κλ) grid posterior gives a mean and covariance. Impacts R_k = ½ (m(+0.5σ_k) − m(−0.5σ_k)) / 0.5 are measured with the fixed-ψ model (posterior-mean shift for a 1σ log-rate shift). If the data carried no ψ-information beyond what is tied to θ, C_marg − C_fix would equal Σ_k R_k R_kᵀ; if ψ were perfectly known it would be 0. The ratio ρ = (C_marg − C_fix)/Σ R Rᵀ per component, and the implied posterior sd of one effective nuisance in prior-σ units, sqrt((1 − C_fix/C_marg)/κ) with κ = Σ R R ᵀ / C_fix (minimum-information value 1/√(1+κ)), summarise it. Prior σ (log-rate): top, DYbb, ZH 0.5; higgs 0.2; HH 0.06.

| true (μ, κλ) | sd(μ, κλ) fixed-ψ model | sd(μ, κλ) marginalised model | impact of top +1σ (Δμ, Δκλ) | impact of DYbb +1σ | ρ (μ, κλ) | implied ψ sd, prior units (min-info) |
|---|---|---|---|---|---|---|
| (1, 1) | 1.59, 2.32 | 1.62, 2.14 | 4.0, 3.8 | 3.5, 3.5 | 0.00, −0.03 | 0.05, ≈0 (0.28, 0.41) |
| (3, 1) | 1.94, 1.63 | 1.98, 1.87 | 1.2, 4.1 | 0.7, 3.0 | 0.10, 0.03 | 0.31, 0.16 (0.81, 0.31) |
| (3, −1) | 1.42, 1.15 | 1.60, 1.27 | −0.3, 5.6 | −3.1, −2.2 | 0.06, 0.01 | 0.21, 0.08 (0.41, 0.19) |

Reading:
- **top and DYbb are very strongly constrained by the data.** A 1σ prior shift (a factor 1.65 in rate) moves the fixed-ψ posterior mean by about 1–6 units, 2–4× the posterior sd, yet the marginalised model's width is within 0–15% of the fixed-ψ width (ρ ≈ 0–0.1). In the Gaussian picture this means the data pin top and DYbb to roughly 0.05–0.3 of their prior σ (rates to about 3–15%, against a 50% prior). ZH, higgs and HH have impacts ≲ 0.5 (often consistent with zero at se ≈ 0.04–0.05) and are not constrained by this method.
- **Consequence for the training prior.** The log-normal prior (σ = 0.5) is much wider than the likelihood, i.e. flat on the likelihood scale for top and DYbb, so the ψ-marginal learned by the head is close to a profile and the double-counting concern (NPLR: a constraint-shaped training distribution counts the auxiliary measurement twice) is small for these two. Plausible but not proven: the estimate is a difference of two covariances from different networks.
- The marginalised model's impacts are ≲ 0.3 (≤ 5–10% of the fixed-ψ ones), i.e. training over ψ removes the ψ-sensitivity (§4.5).

Caveats: (i) ρ is a small difference of two covariances from two different embedders/flows, with resolution about ±0.05 in ρ; "implied sd" is therefore an upper-bound-like estimate, not a measurement; (ii) the Gaussian picture is local: the κλ posterior sd is 1.2–2.3 on a prior range of 15, and the linearity check (fixed model on prior-predictive toys, MSE about truth vs nominal MSE + ΣRRᵀ) holds to ≲ 20% at (1, 1) and (3, −1) but fails for μ at (3, 1) (14.5 vs 3.6); (iii) rate nuisances only, one effective nuisance per θ component; the full I_ψψ is not identified, only its θ-visible projection; (iv) θ₀ values are 3 points, 200 toys each.

### 4.7 Baseline with template MC statistics (Barlow–Beeston), binning choice, and MC-stat toys

**What changed relative to §§1–4.6.** Uncertainties are now exactly two kinds, for both statistics and for the coverage toys: the rate normalisations ψ (as before) and MC statistics. No shape nuisances.
- *Profiled baseline* (`pairs_bbtautau/profile_fit.py`): plain Poisson → Barlow–Beeston-lite. One scale factor γ_b per bin on the total template, constrained by Poisson(τ_b | γ_b τ_b) with τ_b = λ_b² / Σw² (effective MC counts; the HH variance is recomputed at each κλ from the reweighting coefficients) and profiled analytically (γ_b = (n_b + τ_b)/(λ_b + τ_b)). Verified against a scipy optimiser and the τ → ∞ limit (`tests/test_profile_fit.py`).
- *Toys* (`run_kl_matched.py`, default on; `--no-mc-bootstrap` to disable): in addition to the rate nuisances, each group of 10 toys is drawn from a Poisson-bootstrapped copy of the held-out pool (event weight × Poisson(1)), so the truth fluctuates around the templates by an MC-statistical amount. The same toys feed PAIRS, the marginalised and the profiled baseline. PAIRS' own MC-stat enters through training (Stage-2 per-event and Stage-3 weight bootstraps) and through evaluation on pools independent of training. This is somewhat conservative (the held-out pool carries its own MC noise as well as the bootstrap one).
- *Template figure* is always written when a profiled fit is set up (`kl_matched/profile_templates_s<seed>*.png/.json`; `emit_template_figure`): per-process backgrounds, HH at κλ = 1, 3, −1, MC-stat bands, s/b and background relative MC error per bin, against the binned observable ln(1 + s/b).

**Binning (`run_kl_bin_scan.py`, outputs `kl_bin_scan/bin_scan.json`).** Bins are merged from the high-score end until each holds ≥ 0.5 expected s+b events and the total background has relative MC error ≤ a cap; the cap is the only free choice (the analysis requirement is ≤ 30%). Coverage-matched 68% length of the Barlow–Beeston profiled fit, TEST-pool toys only (so the VAL-pool final numbers are not tuned on), 3 classifier seeds, true κλ ∈ {−1, 1, 3, 5}, nominal and DYbb +30% (300 calibration / 300 evaluation toys each):

| MC error cap | bins (mean) | length (nominal / DY+30%) |
|---|---|---|
| 30% | 18.3 | 4.80 / 4.78 |
| 20% | 13.3 | 4.75 / 4.72 |
| 15% | 10.7 | 4.42 / 4.47 |
| **10%** | **7.3** | **3.74 / 4.05** |
| 7% | 5.0 | 3.88 / 4.23 |
| 5% (min s+b 2) | 3.7 | 4.20 / 4.80 |
| 4% (min s+b 4) | 3.0 | 4.53 / 4.92 |

Reading: with the Barlow–Beeston term, more bins is worse, not better: above about 8 bins the bins are low in MC and their γ factors absorb noise, so the length grows by about 25% from 7 to 18 bins. The optimum is at ≈ 7 bins (10% error cap, which satisfies the ≤ 30% requirement), is stable over the three classifier seeds (3.5–3.9 at 7 bins in the nominal mode), and is now the default (`run_kl_matched.py --max-mc-err 0.10`). A single fixed binning, as an analysis would use, is chosen once, and it is best judged at the SM point κλ = 1. The scan table above averages over κλ ∈ {−1, 1, 3, 5}; a κλ = 1-only scan was not run (stopped to save CPU). Instead, the existing full-toy seed-1 runs with both options give at κλ = 1 (nominal / DY+30%): 6.0 / 5.75 for 17 bins (30% cap, `..._klwide_bb.json`) versus 5.1 / 5.5 for 7 bins (10% cap, `..._klwide_bb10.json`), so 7 bins is also the better of the two at the SM point (single seed, noise ≈ ±0.5, so 5–10 bins are not separated there). The binning is tuned for the baseline on TEST-pool toys, separate from the final VAL-pool numbers. Note that this one binning is a compromise across κλ: relative to the earlier many-bin baseline it is shorter at κλ ≳ 2 (by up to 0.8) but longer at κλ ≤ 1 (by up to 1.0), so the baseline's per-κλ curve is not uniformly improved (the mean ratio changed little, ≈ 1.6× → 1.54×). An earlier single-seed ablation (17 bins, 200 / 150 toys) showed the same (4.8 at 17 bins vs 3.8 at 7 bins with Barlow–Beeston; plain Poisson 4.3 at 17 bins).

**MC-stat toys and PAIRS.** In the single-seed ablation the toy bootstrap lengthened PAIRS by about 12% (2.63 → 2.96) and left the baseline unchanged within noise (4.88 vs 4.80 at 17 bins), i.e. including MC statistics in the toys costs PAIRS rather than the baseline. **Result with the new default (7 bins, Barlow–Beeston, bootstrapped toys; 5 baseline seeds, 5 PAIRS heads, κλ ∈ [−1, 6]):** mean coverage-matched 68% length PAIRS 3.01 / baseline 4.63 (1.54×) at nominal rates and 3.17 / 4.95 (1.56×) at DYbb +30%, i.e. the ≈ 1.5× advantage survives the Barlow–Beeston term, the tuned binning and MC-stat toys (PAIRS lengths grew ≈ 6–12% with the bootstrap, the baseline's by a similar amount through the binning/Barlow–Beeston change). Figure: grant figure in §1. Tables in §§1–4.6 predate this setup; their ratios (1.5–1.8×) are unchanged in conclusion but not recomputed.

## 5. Figures

![summary](figures/PAIRSvsClassifier/kl_summary.png)
*Fig. 0 (also the headline figure; [PDF](figures/PAIRSvsClassifier/kl_summary.pdf)). Left: mean 68% κλ belt length vs true κλ (μ = 1), PAIRS and profiled baseline, at nominal rates and as the supremum over the 3×3 rate grid (first pool, baseline classifier seed 1; PAIRS belts are not coverage-corrected here, so use the right panel for the quoted ratios). Right: coverage-matched length ratio, profiled baseline / PAIRS: 68% 1.49 ± 0.13 (nominal ψ) and 1.53 ± 0.13 (prior-predictive); 95% 1.39 ± 0.05 and 1.56 ± 0.08 (bars: replicate, 5 classifiers; dashes with range: first pool, mean and min–max over the 5 PAIRS heads, 1.52 / 1.68 / 1.64 / 1.86 for the original head). `make_kl_summary_figure.py` → `outputs/mu15_lr3/kl_summary/`.*

![attribution](figures/PAIRSvsClassifier/attribution.png)
*Fig. 0b. Attribution ([PDF](figures/PAIRSvsClassifier/attribution.pdf); `make_attribution_figure.py` from the `z0_map.json` / `kl_matched.json` of `mu15_lr3`, `abl_klfixed`, `abl_mu_only`, `abl_nonuis`).*

*Fig. 1 is the grant figure at the top of §1 (the earlier version, from `run_kl_belt_shifts.py` with a marginalised baseline and uncorrected PAIRS lengths, is superseded and removed).*

![example posteriors](figures/PAIRSvsClassifier/kl_examples.png)
*Fig. 2 ([PDF](figures/PAIRSvsClassifier/kl_examples.pdf), raster-embedded). Example κλ posteriors and calibrated 68% sets, ttbar +30% (`run_kl_examples.py`): PAIRS (top) single-peaked, baseline (bottom) often two-humped with disjoint sets.*

![z0 map](figures/PAIRSvsClassifier/z0_map.png)
*Fig. 3 ([PDF](figures/PAIRSvsClassifier/z0_map.pdf), raster-embedded). Original head only; the four extra heads change the median Z0 by ≤ 0.2 at SM–μ = 2 and up to ±0.3 at μ = 3 (§4.3a). Z0 vs true μ (κλ = 1), vs true κλ (μ = 1), at the SM under shifted nuisances, and false-positive rates (`run_z0_map.py`): the PAIRS gain is at κλ ≠ 1 and μ ≳ 1.5; at the SM the curves cross.*

## 6. Open and ongoing

1. **PAIRS-side spread.** Head level is now measured (§4.3a): 5 heads on one embedder give matched 68% lengths 1.84–1.96 (nominal) and 2.05–2.14 (prior-predictive). Embedder-level spread is still only two full trainings (1.84 vs 1.82); a third full training would firm it up. The baseline-classifier spread is now measured on both pools (5 seeds each).
2. **μ-only PAIRS vs baseline (done, A′ in §4.5).** True μ-only model matches the baseline at the SM (Z0 1.40 vs 1.54) and is 10–30% below it at μ ≥ 2 (μ95 1.9 vs 1.45), not above it, so the earlier shortfall of A was the narrow-window construction. Judged within tolerance (one training; μ limit about 30% looser than the baseline), so no second PAIRS seed is planned.
3. **A stronger SM-only classifier is untested.** The multiclass reference ensemble evaluated at κλ = 1 (`ref_sm`) beat the legacy classifier by ≈ 1.3 in Gaussian-limit Z at the SM and at every other κλ (`p3` inputs; [reference-probes](2026-11-30-reference-ensemble-probes.md)). It is the main way the baseline could still be stronger than the 5-seed result suggests. Not a κλ-matched baseline (that is an upper-bound reference). Averaging the scores of several same-recipe seeds is a cheap variant (a few % expected from the ≈ 6% seed spread; not measured).
4. **Shape nuisances (JES/TES) and a template MC-stat term for the profiled fit** are not included; PAIRS has a `norm_shape` mode. Needed before quoting for a full analysis.
5. **Luminosity equivalent** is unmeasured (rerun the baseline at 2, 4, 8× luminosity until its length matches PAIRS); a length ratio r does not translate to r² here (non-parabolic likelihood).
6. **Smeared `p3` inputs** (`p3_thin_s23`): PAIRS has worse held-out calibration there (ACAUC 0.076 vs 0.03); not repeated.
7. **Stage 1 importance-sampling coupling.** PAIRS Stage 1 (`stage1_clf_is = True`) uses a separate, shorter-trained SM classifier for defensive sampling. It is unbiased in principle but couples the two setups; an ablation (rerun without `--stage1-clf-is`) has not been run.
8. **Refresh of the grant figure and salient plots: done** (grant figure and summary figure in §1, coverage-matched, profiled baseline); Figs. 2–3 are unchanged. The grant, summary and attribution figures now carry a PAIRS band from 5 heads. Not done: the replicate PAIRS training as a second PAIRS curve in the grant figure.

Summary impact: `FINDINGSSUMMARY.md` updated (2026-12-14): the old "about 2×" line is replaced by the matched, profiled-baseline numbers above plus the attribution.
