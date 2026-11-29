TODOs
-----
- [x] reweight function takes the _weights_ as inputs for kL reweighting
  (`compute_hh_weights(weights, mu, kl)` in `inference/pairs_bbtautau/physics.py`
  uses the (nom, kl0, kl2) weight columns; tested in `test_pairs.py`)
- [x] implement normalizing flows (`ConditionalSplineFlow2D` in `models.py`)
- uncertainty on e.g. sumET in top?
- jES/jER and uncertainties
- event-wide transformer?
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
