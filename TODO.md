TODOs
-----
- [x] reweight function takes the _weights_ as inputs for kL reweighting
  (`compute_hh_weights(weights, mu, kl)` in `inference/pairs_bbtautau/physics.py`
  uses the (nom, kl0, kl2) weight columns; tested in `test_pairs.py`)
- [x] implement normalizing flows (`ConditionalSplineFlow2D` in `models.py`)
- uncertainty on e.g. sumET in top?
- jES/jER and uncertainties
- event-wide transformer?
- simplify the per-event inputs: drop the 16 hand-built event-level invariants
  (`evt_invariants` in `data.py`: masses, pT's, ΔR, H_T, ...) and the derived
  per-jet kinematics (log pT, η, cos/sin φ, log|p|), and feed only whitened
  (px, py, pz) plus the tag bits (b, c, τ) per object into the set transformer
  (`PerEventEmbedder` in `models.py`). Compare against the current inputs on Stage 1 val NLL, the
  `check_llr_embedding.py` AUC vs the raw oracle, and test NLL. Watch: jets are
  massless in the CSV, so (px, py, pz) is the full per-jet information; the
  transformer may need more depth/width to learn pair masses itself; heavy-tailed
  momenta may need a log/signed-log transform before whitening; `n_jets` beyond
  `max_jets` is currently passed via the invariants and would be lost; the
  JES/TES/JER shape nuisances act on (px, py, pz) directly, so they keep working
- speed up Stage 3 on-the-fly sampling (`VectorizedAggregateSampler.sample_batch` in
  `physics.py`). At production settings an epoch takes ~36 s, almost all of it spent
  building aggregates. Each batch draws one Poisson count per pool event per set
  (256 × ~6e5, ×2 with MC bootstrap), then does a 256 × 6e5 × 256 matmul, so the batch is
  now chunked into 32-set pieces to avoid the macOS MPS "Impacting Interactivity" kill.
  Options: (a) sparse sampling, i.e. draw each process's total count and then gather that
  many events (~8× less work at N ≈ 7.7e4); (b) vectorise the per-set Python loop over
  nuisance rate multipliers; (c) fewer on-the-fly batches per epoch, mixed with cached
  sets. Time sampling against the training step first.
- test whether the widened Stage 1 μ range costs discovery power. In `outputs/prod_s23`, PAIRS
  reaches Z0 ≈ 1.08 at the SM against ≈ 2.0 for the binned classifier fit, matching the
  linear probe and S_raw = Σ ln(1+p_s/p_b) (≈ 0.93) rather than the yield-weighted S (1.56).
  See FINDINGS.md. Hypothesis: with `--stage1-mu-max 150`, the embedding learns the per-event
  function that is optimal at large s/b, and mean pooling cannot re-weight events for μ ≈ 1.
  Retrain Stage 1 with a μ range closer to the target prior (e.g. 10–30, possibly with
  classifier IS for signal content), then rerun `--stage from_stage2` and
  `run_z0_comparison.py`. Also try a larger ℓ.
- establish the κλ case for PAIRS. The per-event sufficient statistic for (μ, κλ) is
  ~3-dimensional: p_s(x|κλ) = Σ_j c_j(κλ) f_j(x) over the κλ = 1, 0, 2 basis, so at small
  s/b the set statistic is Σ_i f_j(x_i)/b(x_i) for each j. A nominal 1D classifier keeps only one
  direction. (1) Linear-probe T̄ against all three sums Σ f_j/b, using the embeddings
  already in `stage2_cache/`. (2) Compare against realistic baselines: the classifier score
  binned in m_HH categories, and a κλ-parametrised classifier. (3) Report κλ intervals and
  coverage at the SM, near the interference minimum (κλ ≈ 2.4) and on both sides of the
  yield degeneracy. κλ marginal coverage is currently the weak spot (ACAUC 0.048 against
  0.017 for μ in `outputs/prod_s23`).
- extend the Z0 comparison beyond the single SM point. Every Z0 so far (`run_z0_comparison.py`,
  `run_probe_sufficiency.py`) is the median significance at true (μ, κλ) = (1, 1) and one
  fixed nuisance point. That favours statistics tuned to the SM: the simple SM-vs-background
  ratio is Neyman–Pearson optimal there, and `lin_emb`/`lin_counts` are fitted on SM vs
  background at nominal. (1) Z0 maps over the true point: Z0 vs μ at κλ = 1, and vs κλ at
  μ = 1 (including κλ ≈ 2.4, 5 and −3), for PAIRS q0, the binned fit and the ladder rungs.
  (2) A calibration an analysis could actually use: build the μ = 0 null with nuisances drawn
  from their prior (prior-predictive / hybrid null), or take the worst-case p over nuisances.
  Report power and false-positive rates under it, alongside the current naive (nominal null)
  and oracle (true-ψ null) calibrations
- [x] faster data loading (selected events cached to `cache/*.npz` in `data.py`)
- tau- and b-tagging
- fake taus and b-jets
- [x] train discriminant + binned likelihood fit (`NominalClassifier` +
  `BinnedClassifierNuisanceModel` in `benchmarks.py`; library code, not yet wired
  into a CLI script; marginalization over nuisances is done by sampling)
- kL vs xsec posteriors
- add discriminator loss component that decays to zero after many steps (to help
  with convergence)

Things to check
---------------
- what are per-jet and per-event features in sig and bkg?
- are backgrounds correct? make some plots...
- [x] coverage (ACAUC, 2D HPD and marginals, in `metrics.py` and `run_pipeline.py` output)
