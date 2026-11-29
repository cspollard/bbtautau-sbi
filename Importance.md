# Importance sampling rare signal events in PAIRS stage 1

Context: PAIRS (Wehenkel, Kagan, Heinrich, Pollard; arXiv:2605.07972) pretrains a mean-pool Deep Set encoder on sets of size N ≤ 2, then freezes it and finetunes the head on pre-aggregated embeddings. Signal events are so rare that pairs almost never contain them. We have an estimate ŵ(x) ≈ psig(x)/pbkg(x). Note: the paper does not treat weighted training; this is derived reasoning, not a published result.

## Core rule

**Put the importance weights in the stage-1 loss, not in the mean-pool.**

- Theorem 1 is a statement about the optimum of the *true* joint objective E_{θ,X~p}[log q(θ|T(X))]. Sampling events from a tilted proposal changes that optimum (the tilt normalization depends on θ). Per-example loss weights restore the original population objective, so the theorem applies unchanged.
- Keep plain mean-pooling in training and deployment. The Cauchy-equation argument needs additive pooling, and real data are already unbiased draws from p, so applying 1/w at deployment would introduce bias.

## Recipe

Choose a tilt function h(x) > 0, e.g. `h = 1 + λ·ŵ(x)` (defensive: bounded below). Sample each event from

    r(x | θ, ψ) = p(x | θ, ψ) · h(x) / Z(θ, ψ)

and weight each training set's loss by

    w_set = ∏_i  Z(θ, ψ) / h(x_i)

with `Z(θ,ψ) = (1−θ)·E_bkg[h] + θ·E_sig[h | ψ]` (or from the rejection-sampling acceptance rate at that (θ,ψ)).

## Requirements / pitfalls

1. **Weight by the h you actually sampled with**, not by the true psig/pbkg. Errors in ŵ then only cost efficiency, not correctness.
2. **Do not drop Z(θ,ψ).** It depends on θ (and ψ). Omitting it, or batch-normalizing weights, leaves a θ-dependent bias.
3. **Tilt conditionally on (θ, ψ).** The point of N=2 is to expose coupling via the shared nuisance ψ. Never build pairs from a pooled bank of events drawn under different ψ.
4. **Ensure enough signal–signal pairs.** ψ information lives in pairs with two signal-like events, whose frequency scales like θ′² (θ′ = effective tilted signal fraction). Aim for θ′ of O(0.1–1). A pair-level tilt h(x₁)h(x₂) is equivalent.
5. **Keep h ≥ h_min > 0.** Full support is assumed by the theorem (assumption S) and it bounds weight variance.
6. **Weighted loss reduces gradient variance but not the loss's emphasis**: signal-rich pairs still contribute little to the objective, so check the encoder actually learns that region. N=2 keeps weights to a product of only two factors (no exponential variance growth).
7. **Stage 3 cannot repair an insufficient encoder** (it only refits the head on frozen embeddings), so stage 1 must be right.

## Alternatives

- **Enrich θ rather than x.** Sufficiency is a property of the likelihood, not the prior. If rarity comes from the prior concentrating at tiny signal fractions, widen it in stage 1 (e.g. log-uniform), use no loss weights, and restore the true prior in stage 3. Caveat: assumes the learned statistic still holds at the small-θ end (plausible under the EF assumption, not guaranteed).
- **Mixture-label weights.** If the simulator exposes the component label, sample labels at θ′ and weight each event by θ_c/θ′_c. Exact; needs neither ŵ nor Z.
- **Stage 3 with small Nθ.** Stratify on signal count K ~ Bin(N, θ′) and weight by `Bin(K; N, θ) / Bin(K; N, θ′)`: one scalar weight instead of an N-fold product.

## Validation

Test first on a small case with a known reference (e.g. the paper's bump hunt, compared against MCMC at N=100). Check posterior width and calibration across ψ and θ, comparing weighted-tilt training against an unweighted baseline.
