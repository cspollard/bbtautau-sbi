# 2026-11-29: PAIRS vs a binned classifier fit, default settings

Status: superseded (baseline only). Current best settings are in [FINDINGSSUMMARY.md](../FINDINGSSUMMARY.md).  
Runs: `default`; Code: `run_binned_classifier.py`, `run_pipeline.py`.

**Settings.** `run_pipeline.py --stage all` with all defaults (k=1, `stat_only`, ℓ=16), output in `inference/outputs/default`. The comparison was run with `run_binned_classifier.py` on 2000 identical test sets, using a binned ln(1+s/b) fit at the nominal nuisance point. The fit used 17 bins, which is what was left of the 25 requested after merging bins to keep S+B ≥ 0.5 per bin.

| Method | Test NLL | RMAE μ / κλ | ACAUC 2D | Calibrated Z0 (SM) | μ95 (SM) |
|---|---|---|---|---|---|
| PAIRS | 4.158 | 0.211 / 0.192 | 0.0106 | −0.07 | 9.16 |
| Binned classifier | 3.445 | 0.192 / 0.162 | 0.0225 | 0.72 | 7.90 |

The prior NLL is 5.011.

- **Stage 1 barely trained.** Its validation NLL was 5.018 against 5.011 for the prior. So the default PAIRS run is a weak baseline, and the binned fit beating it is expected.
- **PAIRS Z0 ≈ 0.** The leading hypothesis is that the flow's density spills over the μ=0 boundary, giving q0 ≈ 1.5 for both null and SM sets. This has not been tested.
- **Binned Z0 tails.** The binned fit's lower Z0 tail is odd: its 16th percentile is −3.29, because many sets tie at q0 = 0.

**Plots** (local only): [PAIRS vs binned classifier](../inference/outputs/default/binned_classifier/figs/pairs_vs_binned.png), [ACAUC calibration](../inference/outputs/default/figs/calibration_acauc.png), [SM posterior](../inference/outputs/default/figs/posterior_sm.png), [Stage 1 loss](../inference/outputs/default/figs/stage1_loss.png), [Stage 3 loss](../inference/outputs/default/figs/stage3_loss.png).

**Takeaway.** Use the production settings above for any PAIRS comparison. The defaults are not representative.
