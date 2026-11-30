# 2026-11-29: full production run, calibrated Z0 and nuisance robustness

Status: partly superseded. Its μ-range hypothesis was not supported ([mu30](2026-11-29-stage1-mu30.md)); the power gap closed with longer Stage 1 training ([mu15-long](2026-11-30-stage1-mu15-long.md)) and a higher Stage 3 learning rate ([stage3](2026-11-30-stage3-lr-and-tilt.md)).  
Runs: `prod_s23`; Code: `check_llr_embedding.py`, `run_benchmarks.py`, `run_pipeline.py`, `run_z0_comparison.py`.

**Settings.** Stage 1 is the production checkpoint (settings in the next section). Stage 2, Stage 3 and eval were retrained in a copy, `inference/outputs/prod_s23`, using `run_pipeline.py --stage from_stage2` with the production flags:
- Stage 3 drew fresh aggregates on the fly during training, as `--stage all` does;
- the run stopped at the maximum of 80 epochs, taking 45 min;
- `prod_s23` is not bit-identical to any earlier Stage 3.

The commands, logs and figures are under `outputs/prod_s23/`. The `*.log` files are next to it, and plots are in `figs/`, `binned_classifier/figs/` and `z0_comparison/`.

**Posterior quality.** All methods were evaluated on 2000 prior-sampled test sets; the prior NLL is 5.011.

| Method | NLL | RMAE μ / κλ | ACAUC 2D / μ / κλ |
|---|---|---|---|
| PAIRS, cached `agg_test` (nuisances drawn from the prior) | 2.608 | 0.168 / 0.079 | 0.050 / 0.018 / 0.047 |
| PAIRS, fresh sets at the nominal nuisances | 2.434 | 0.164 / 0.076 | 0.010 / 0.016 / 0.043 |
| Binned classifier (17 bins, nominal) | 2.585 | 0.170 / 0.095 | 0.053 / 0.009 / 0.009 |
| Binned 2D (m_bbττ, m_bb), from `run_benchmarks.py` | 3.082 | 0.196 / 0.098 | 0.048 |

The PAIRS row from `run_benchmarks.py` is NLL 2.514, ACAUC 2D 0.011.

PAIRS has the best NLL and κλ point estimates. Its κλ marginal coverage (ACAUC about 0.045) is clearly worse than the binned fit's (0.009). Its 2D coverage is worse on the cached test sets than on fresh nominal sets. Neither problem is understood yet. One candidate: Stage 3 trains on MC-bootstrapped sets, while the test sets are not bootstrapped.

**Embedding check** (`check_llr_embedding.py`). AUC is 0.966 for the raw classifier, 0.968 for a linear probe and 0.972 for an MLP probe. Pearson r is 0.936 for the linear probe and 0.963 for the MLP probe. These are the same as in the next section, since the Stage 1 checkpoint is the same.

**Calibrated discovery significance** (`run_z0_comparison.py`). The SM sets have μ=1, κλ=1. Each point uses 1000 SM sets and 2000–4000 null sets, and the full study took 24 min. The table gives the median Z0, with 16th–84th percentiles in the JSON. "Oracle" calibrates on null sets at the same nuisance point.

| Statistic | Z0, nominal | Z0, oracle calibration at shifted points | FPR at Z>2, naive calibration, shifted points |
|---|---|---|---|
| Linear probe of T̄ | 0.94 | 0.76–1.05 | 0% or 100% |
| S_raw = Σ ln(1+p_s/p_b) | 0.92 | 0.74–1.05 | 0% or 100% |
| S_yield (includes s_tot/b_tot) | 1.56 | 1.40–1.80 | 0–97% |
| Binned fit, nominal templates | 2.09 | −0.07–1.00 | 0% or 100% |
| Binned fit, nuisances marginalised (32 draws) | 2.01 | 0.21–2.18 | 0–10.8% |
| PAIRS Stage 3 posterior | 1.08 | 0.90–1.16 | 0.5–5.3% |

The shifted points are top ±1σ, DYbb ±1σ, and top +1σ with DYbb −1σ, with σ = 0.5 on the log normalisation. The nominal FPR is 2.3%.

- **Robustness.** Only PAIRS and the marginalised binned fit hold up when the true nuisances move. Every statistic that ignores nuisances is fully fooled: its false-positive rate is 100% for upward background shifts. PAIRS keeps a near-nominal false-positive rate (at most 5.3%) and a stable Z0 of about 1 at every point. The marginalised binned fit does slightly worse on DYbb +1σ (10.8%), and its power collapses at DYbb −1σ (oracle Z0 0.21). That collapse may be an artefact of using only 32 nuisance draws.
- **Power: PAIRS gives about half the binned fit's Z0** at the nominal point (1.08 against 2.0), and μ95(SM) is 6.5 against 5.3. PAIRS's power matches the linear probe and S_raw (about 0.93), not the better-weighted S_yield (1.56) or the binned fit.
  - This fits the probe result in the next section: the embedding learned ln(1+p_s/p_b) with the classifier's class-balanced weighting. That function is the right one when s/b is large. Stage 1 sees large s/b, because it samples μ up to 150.
  - At μ≈1 the optimal per-event function is ln(1 + μ·(s/b)·r), whose curvature is different. A mean-pooled embedding cannot re-weight events after the fact.
  - **Hypothesis (untested):** Stage 1's widened μ range makes the learned statistic suboptimal near μ=1. A Stage 1 μ range closer to the target prior, or ℓ large enough to span ln(1+c·r) for several c, should close the gap.
**Plots** (local only, because `outputs/` is git-ignored):
- [Z0 against nuisance point](../inference/outputs/prod_s23/z0_comparison/z0_vs_nuisance.png)
- [PAIRS vs binned classifier](../inference/outputs/prod_s23/binned_classifier/figs/pairs_vs_binned.png)
- [benchmark comparison](../inference/outputs/prod_s23/figs/benchmark_comparison.png)
- [ACAUC calibration](../inference/outputs/prod_s23/figs/calibration_acauc.png)
- [SM posterior](../inference/outputs/prod_s23/figs/posterior_sm.png)
- [posterior contours](../inference/outputs/prod_s23/figs/posterior_contours_grid.png)
- [predicted vs true](../inference/outputs/prod_s23/figs/predicted_vs_true.png)
- [Stage 1 loss](../inference/outputs/prod_s23/figs/stage1_loss.png)
- [Stage 3 loss](../inference/outputs/prod_s23/figs/stage3_loss.png)
- [LLR oracle vs embedding](../inference/outputs/prod_s23/figs/llr_oracle_vs_embedding.png)
- [yields vs κλ](../inference/outputs/prod_s23/figs/yields_vs_kl.png)

- **PAIRS q0 at μ=0** does not look like the boundary leak suspected for the default run: the null false-positive rate is nominal (2.2% at Z>2).
