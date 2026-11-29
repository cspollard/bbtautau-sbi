# bbtautau-sbi

Simulation-based inference (SBI) over event ensembles in a relevant particle-physics setup: joint Bayesian inference of the di-Higgs signal strength $\mu_{HH}$ and the Higgs self-coupling modifier $\kappa_\lambda$ from $HH \to b\bar{b}\tau^+\tau^-$ events, using the PAIRS framework ([arXiv:2605.07972](https://arxiv.org/abs/2605.07972)).

> **Results so far:** see [`FINDINGS.md`](FINDINGS.md). It covers the Stage 1 embedding against the classifier statistic, PAIRS against a binned classifier fit, and the settings behind each number.

## Layout

- [`rivet/`](rivet/README.md) — Monte Carlo generation chain (MadGraph5_aMC@NLO -> Pythia 8 -> Rivet `tautaujets` analysis) that writes the per-process CSV event files (and `.csv.meta` files with `n_gen=`) consumed by the inference code.
- [`inference/`](inference/README.md) — PyTorch implementation of the PAIRS pipeline (`pairs_bbtautau/`), CLI scripts (`run_pipeline.py`, `run_benchmarks.py`, `scan_embed_dim.py`, `check_llr_embedding.py`) and tests. See [`inference/README.md`](inference/README.md) for setup (`uv sync`; `uv run ...`), usage, and architecture, and [`inference/TEST_SUMMARY.md`](inference/TEST_SUMMARY.md) for the test list and past-run configuration.
- Design notes: [`inference/WeightedPAIRS.md`](inference/WeightedPAIRS.md) (MC-stat bootstrap and weighted Stage 1), [`Importance.md`](Importance.md) (importance sampling of rare signal events in Stage 1), [`MCPlan.md`](MCPlan.md) (MC sample sizes and generation plan), [`TODO.md`](TODO.md).

## Quick start

```bash
cd inference
uv sync
uv run pytest -v
uv run python run_pipeline.py --stage all   # needs HH.csv, top.csv, DYbb.csv, ZH.csv, higgs.csv (+ .meta) in inference/
```

The CSV files and `loop_sm_hh` / MadGraph outputs are not tracked in git (`*.csv` is git-ignored under `inference/`); generate them with the chain in `rivet/` and copy or symlink them into `inference/`.

## TODO

- [ ] **Locate the missing HH MadGraph cards.** `rivet/HH.MG` (and `rivet/HH-kl5.MG`) copy `HH_reweight_card.dat` and `HH_madspin_card.dat` into the process `Cards/`, but neither card is tracked in git or present in the working tree. They were previously named `HH-rw_reweight_card.dat` / `HH-rw_madspin_card.dat`. Find or recreate them and commit them (see [`rivet/README.md`](rivet/README.md) and [`MCPlan.md`](MCPlan.md)).
