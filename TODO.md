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
- [x] speed up Stage 3 on-the-fly sampling (`VectorizedAggregateSampler.sample_batch` in
  `physics.py`): split-K sampler matmul, exact analytic HH sampler and vectorised rate
  multipliers (commits 632d88b, 7a99e04)
- [x] test whether the widened Stage 1 μ range costs discovery power. Not supported at 60 epochs
  (`mu30`); the embedding gap closed with longer, larger-batch Stage 1 training at μ ≤ 15
  (`mu15_long`). See [FINDINGSSUMMARY.md](FINDINGSSUMMARY.md)
- separate μ range from training length in Stage 1: `mu15_long` changed both at once. Run
  μ ≤ 30 (or ≤ 150) at 120 epochs, batch 2048, and compare `lin_emb` and PAIRS Z0
- establish the κλ case for PAIRS. The per-event sufficient statistic for (μ, κλ) is
  ~3-dimensional: p_s(x|κλ) = Σ_j c_j(κλ) f_j(x) over the κλ = 1, 0, 2 basis, so at small
  s/b the set statistic is Σ_i f_j(x_i)/b(x_i) for each j. A nominal 1D classifier keeps only one
  direction. (1) Linear-probe T̄ against all three sums Σ f_j/b, using the embeddings
  already in `stage2_cache/`. (2) Compare against realistic baselines: the classifier score
  binned in m_HH categories, and a κλ-parametrised classifier. (3) Report κλ intervals and
  coverage at the SM, near the interference minimum (κλ ≈ 2.4) and on both sides of the
  yield degeneracy. κλ marginal coverage is currently the weak spot (ACAUC 0.048 against
  0.017 for μ in `outputs/prod_s23`).
- [x] extend the Z0 comparison beyond the single SM point (done in `run_z0_map.py`, see
  [findings/2026-11-30-z0-map.md](findings/2026-11-30-z0-map.md); the worst-case-p calibration is not done). Every Z0 so far (`run_z0_comparison.py`,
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
