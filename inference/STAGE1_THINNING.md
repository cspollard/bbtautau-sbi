# Stage 1 thinning: training on a p_s/p_b-thinned model

Code: `aff43e3` (`--stage1-is-mode thin`, `--stage1-thin-mu0`). First run: `outputs/p3_thin_sm_mu15`.

## Problem

Stage 1 trains on batches of small sets, 95% of them with N = 2. Under the nominal model almost every slot is background. Most backprop budget goes on sets that carry almost no information about μ or κλ.

Reweighted (unbiased) importance sampling did not fix this:

| run | `lin_emb` | linear R² |
|---|---|---|
| `within`, 90/10 | 0.46 | 0.28 |
| `within`, 50/50 | 1.26 | 0.76 |
| `split`, thirds | 0.77 | 0.66 |

The per-set weight is the product of the slot weights. So:
- reweighting leaves the objective unchanged. It can only move gradient noise around;
- in split mode, sets that contain an oversampled HH slot get weight ≈ 3π_HH ≪ 1, which wastes the very draws we wanted.

## Logic

**1. A θ-independent thinning leaves the Stage 1 target unchanged.**
- The model is an extended model with intensity λ(x | θ, ψ) = μ s(x | κλ) + Σ_b ψ_b b(x).
- Thinning keeps each event with probability ∝ π(x). This gives a new model with intensity λ(x | θ, ψ) π(x).
- Its log-likelihood is Σ_i ln λ(x_i | θ, ψ) + Σ_i ln π(x_i) − ∫λπ.
  - The middle term does not depend on θ.
  - The last term depends on θ only, not on the data.
- So the per-event statistic that is sufficient for θ is the same function, ln λ(x | θ, ψ), under both models.
- Stage 1 only has to deliver an embedding that captures it.

**2. The bias is confined to Stage 1, so no weights are needed.**
- Stage 1's flow learns the posterior of the thinned model. That posterior is biased, but it is never used.
- Stage 3 freezes the embedding and retrains the posterior on unthinned data. The final inference is therefore calibrated on the true model.
- This is the analogue of a prescaled trigger: the selection is deliberately biased, but it is known and θ-independent.

**3. Choice of π for N = 2 training.**
- Training sets are not a kept subsample of a fixed dataset, so there is no keep budget and no price parameter.
- The question is how to spread training draws over x. Under q ∝ λπ, the information per draw is u(x)²/π(x), where u is the per-event score.
- Minimising the gradient noise of the information-weighted objective gives π ∝ |u| (relative to λ).
- For μ at fixed κλ, the score is u_μ = s/(μs + b). Write r = p_s/p_b for the normalised density ratio, with background mean 1, and S, B for the total yields. Then u_μ ∝ r / (1 + μ S r / B):
  - linear in r in the background-dominated bulk;
  - constant once s/b ≳ 1, where every event is maximally informative about μ.
- The normalisation nuisances add a non-zero score for background-like events. So the bulk must not be thinned to zero: it carries the rate (ψ) information.
- Taken together, this gives a floor of 1, linear growth, and saturation:

  **π(x) = (1 + r) / (1 + r / r_sat),  r_sat = B / (μ₀ S),  μ₀ = 1, κλ = 1.**

  π runs from 1 in the bulk to about r_sat (≈ 1 + r_sat) where s/b ≥ 1 at μ₀.
- r is the smeared shape-marginal reference ensemble's ratio score: p_s averaged over the κλ prior, p_b over the rate prior. It is already normalised to background-weighted mean 1.

**4. What the thinning should do.**
- Background: ⟨π⟩_b ≈ 1 + E_b[r] ≈ 2, roughly flat, so the bulk is still well represented.
- The extra background draws go to the signal-like tail.
- HH slot share: boosted by about ⟨π⟩_HH / ⟨π⟩_b ≈ E_s[r]/2, capped by r_sat.
- Unlike the 90/10 tilt, the HH draws are not concentrated: π saturates, so the most extreme events do not dominate.

## Implementation (`pairs_bbtautau/physics.py`, `ProcessSampler`)

- `thin_keep_probability(r, r_sat)` gives π. Thin mode replaces the event scores by π(r) and reuses the existing "tilt within each process" machinery with mixture a = 1, so events are drawn ∝ w·π:
  - background: per-process CDFs;
  - HH: the analytic κλ-dependent prefix-sum sampler.
- r_sat = B_nominal / (μ₀ · S_SM · K), from the training split's yields.
- Process shares per set: Y_p(θ, ψ) · ⟨π⟩_p.
  - Backgrounds: ⟨π⟩_b is precomputed over the MC-weight distribution.
  - HH: ⟨π⟩_HH(κλ) = Σ w_i(κλ) π_i / Σ w_i(κλ), from the same prefix sums. Negative-weight clamping is ignored in this ratio.
- `return_is_weights` returns all ones, so the loss is unweighted.
- `proposal_summary()` adds `slot_share_true` and `slot_share` per process at μ = 1, κλ = 1, nominal rates. These appear in the `[stage1 IS]` log lines.

In `stages.py` (`train_stage1`):
- thin mode requires a reference ensemble with the `ratio` score, and raises otherwise;
- the validation sets come from the same thinned model, so validation NLL tracks the training objective;
- the log line gives `mu0` and `r_sat`.

Tests (`tests/test_pairs.py`):
- `test_thin_mode_sampler_draws_thinned_model` checks:
  - unit weights;
  - process shares ∝ Y_p⟨π⟩_p at μ = 0.5, κλ = 2;
  - within-process feature means under w·π;
  - HH enrichment in the summary;
  - input validation.
- The Stage 1 smoke test also covers thin mode, and rejecting thin mode with the posterior score.

## Sampler as built for `p3_thin_sm_mu15` (training split, μ = 1, κλ = 1)

r_sat = 1869.

| process | slot share, true | slot share, thinned | 1/Σq², flat | 1/Σq², thinned |
|---|---|---|---|---|
| top | 0.719 | 0.660 | 442 000 | 45 000 |
| DYbb | 0.278 | 0.297 | 300 000 | 26 000 |
| ZH | 0.0025 | 0.0099 | 4 955 | 385 |
| higgs | 0.0003 | 0.0004 | 9 808 | 865 |
| HH | 0.0005 | **0.033** | 27 690 | 5 884 |

- HH's share is boosted about 63×. It now accounts for about 6% of N = 2 sets, against about 0.1% before.
- The draws within the backgrounds are spread over about 10% of the events. That is about 6× more than under the 50/50 `within` tilt.
- r_sat is large, so a small signal-like background tail still gets π up to about 10³. If this proves too concentrated, a lower cap is the obvious knob, for example a larger μ₀.

## Caveats

- **Validation NLL is not comparable with the earlier runs.** It is measured on the thinned model, so "val NLL − prior NLL" no longer means the same thing. Compare runs on the probes: `lin_emb`, per-event R², `probe_yield_local`.
- **π targets μ information at κλ = 1 only.** The κλ shape information is reached through r, which is averaged over the κλ prior, not through its own score.
- **r_sat is set at μ₀ = 1.** This is a choice, not an optimum. A larger μ₀ saturates earlier and enriches signal less.
- **Stage 3 must stay unthinned.** Only Stage 1 uses thin mode.
