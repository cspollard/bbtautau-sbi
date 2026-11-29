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
