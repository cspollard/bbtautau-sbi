# 2026-11-30: Reference ratio ensembles, and Stage 1 probes against them (p3 + augmentation vs legacy inputs)

Status: current.  
Runs: `reference_ratio_p3_nominal`, `reference_ratio_p3_marginal`, `p3_aug_mu15` (Stage 1 only), `mu15_lr3` (its Stage 1 checkpoint); Code: `run_reference_ratio.py`, `check_llr_embedding.py --reference`, `run_probe_sufficiency.py --checkpoint stage1_best.pt --reference`.

**Questions.**
1. Are the two 5-seed multiclass reference ensembles (p3 inputs, flip/rotation augmentation) calibrated? One is trained at nominal shapes, the other on JES/TES/JER prior-marginal densities.
2. Does Stage 1 retrained with the new event path (whitened jet px/py/pz and tags, masses only as event features, augmentation) keep the per-event and per-dataset information the reference ensemble has? How does it compare with the old legacy-input Stage 1?

**Settings.**
- **Ensembles:** `run_reference_ratio.py` defaults, 5 members × 60 epochs × 200 batches, config `mu15_lr3` (rate-only nuisances; shape-prior σ: JES 0.03, TES 0.03, JER 0.05). Each took 23–28 min and peaked at 4.4 GB.
- **Stage 1 (`p3_aug_mu15`):** the recommended settings (μ ≤ 15, 120 epochs, batch 2048, patience 120, `--stage1-clf-is`, n2 fraction 0.95, ℓ = 256, k = 3) with p3 inputs and augmentation, the new defaults. It took 33 min and peaked at 4.5 GB.
- **Probe reference:** the nominal ensemble's ln p_s/p_b at κλ = 1 in every probe.
- **New bin rule:** every bin used for interpretation, and every closure bin, is merged until the background has relative MC error √Σw²/Σw ≤ 20%. For closure, this applies to the reweighted background prediction. This gives 7 bins in the binned fit, where the old 0.5-events-per-bin rule gave 17.

**Results: ensembles (test split; the marginal ensemble's test split is shape-marginal).**

| | nominal | marginal |
|---|---|---|
| Ensemble CE, calibrated (members) | 1.181 (1.193–1.197) | 1.193 (1.201–1.209) |
| SM ln s/b closure χ²/ndf, MC-supported bins | 38/15 | 43/16 |
| Sum rule Σ_b w ŝ/b̂ / S, κλ = −3, 1, 5 | 1.22, 1.10, 1.38 | 1.03, 1.06, 1.02 |
| κλ-prior closure: bins after merging, N/P total | 3, 0.86 | 17, 1.06 |
| Z_lin at the SM (linear statistic, Gaussian limit) | 3.47 | 3.71 |

- Without the MC-support rule, the nominal ensemble's χ² reached 10⁷. Those values came from bins whose prediction rested on one background event.
- After merging, both ensembles close at the SM to about 10–15% per bin.
- The nominal ensemble still over-predicts s/b at extreme κλ for a few heavy background events: the κλ-prior closure needs merging down to 3 bins, and the sum rules are 1.2–1.4. The shape-marginal ensemble does not show this. Smearing appears to regularise those events.
- The legacy binary classifier's Z_lin varied from 1.30 to 2.15 between two retrainings, so the reference-vs-legacy difference is not stable.

**Results: per-event probes (5000 test events per class, HH SM vs background mixture).**

| Stage 1 | linear clf r vs ref | MLP clf r vs ref | linear regression R² vs ref | MLP regression R² vs ref | raw oracle AUC |
|---|---|---|---|---|---|
| `p3_aug_mu15` (new) | 0.82 | 0.96 | 0.79 | 0.94 | 0.960 |
| `mu15_lr3` (legacy inputs) | 0.89 | 0.95 | 0.86 | 0.94 | 0.966 |

The reference AUC is 0.978. The MLP regression probe on the embedding reaches AUC 0.968 for the new Stage 1 and 0.970 for the old.

**Results: per-dataset probes and calibrated Z0 (SM, nominal nuisances; same reference, binning, null and SM sets for both rows).**

| Stage 1 | `lin_emb` | `mlp_emb` | `probe_yield_local` (lin / MLP) | local S_yield r (lin / MLP) |
|---|---|---|---|---|
| `p3_aug_mu15` | 1.76 | 1.52 | 1.82 / 1.55 | 0.77 / 0.70 |
| `mu15_lr3` | 2.26 | 2.02 | 2.35 / 2.21 | 0.86 / 0.84 |

Embedding-independent statistics, from the same run:
- S_yield (reference ln(1 + s/b), unbinned): 2.92;
- `lin_counts`: 2.71;
- `mlp_counts`: 2.70;
- binned fit, simple / q0 ladder: 2.69 / 2.68;
- S_raw: 1.11.

**Conclusions.**
- **The reference ensemble raises the bar.** The binned fit on the reference score reaches Z0 2.68, against about 2.1 with the legacy classifier, and the unbinned S_yield reaches 2.92. The best embedding read-out (2.26) is now about 0.45 short of the binned fit. The Stage 1 embedding is the bottleneck again, measured against the stronger reference.
- **p3 inputs with augmentation make Stage 1 worse** at the same training budget:
  - `lin_emb` 1.76 against 2.26;
  - linear per-event R² 0.79 against 0.86;
  - the raw-event oracle on p3 inputs also does slightly worse (AUC 0.960 against 0.966).
  
  Stage 1 val NLL hardly moved (5.4139 against 5.4134), confirming again that it is a poor guide. Raw momenta make the network learn invariant-mass-like features that the legacy inputs provided. The reference ensemble does learn them (AUC 0.978) with far more training per member.
- **The per-event information is in the embedding, but not linearly.** An MLP recovers R² 0.94 for both embeddings. N·T̄ is a sum, so only the linear part survives aggregation. That is why the per-dataset MLP probes on [N·T̄, N] do no better than linear (`mlp_emb` < `lin_emb`): at set level a non-linear read-out cannot undo the sum, and with 4000 training sets it overfits.
- **What Stage 1 should do instead:** put ln(1 + s/b), or s/b itself, linearly into the embedding. Options include a distillation term toward the reference ensemble's per-event ratio, or using the reference ensemble for the Stage 1 importance sampler.

Summary impact:
- Best numbers: binned fit on the reference score (2.68), S_yield on the reference (2.92), `lin_counts` (2.71).
- Current beliefs: the "embedding is no longer the bottleneck" belief is revised.
- Recommended settings: keep legacy inputs for Stage 1 until p3 is trained longer or distilled.
- Open questions: added.
