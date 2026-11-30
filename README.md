# bbtautau-sbi

Simulation-based inference (SBI) over event ensembles in a relevant particle-physics setup: joint Bayesian inference of the di-Higgs signal strength $\mu_{HH}$ and the Higgs self-coupling modifier $\kappa_\lambda$ from $HH \to b\bar{b}\tau^+\tau^-$ events, using the PAIRS framework ([arXiv:2605.07972](https://arxiv.org/abs/2605.07972)).

> **Results so far:** see [`FINDINGSSUMMARY.md`](FINDINGSSUMMARY.md), which links to the individual findings in [`findings/`](findings/). They cover the Stage 1 embedding against the classifier statistic, PAIRS against a binned classifier fit, and the settings behind each number.

## Layout

- [`rivet/`](rivet/README.md) — Monte Carlo generation chain (MadGraph5_aMC@NLO -> Pythia 8 -> Rivet `tautaujets`) that writes the per-process CSV event files (and `.csv.meta` files with `n_gen=`) read by the inference code.
- [`inference/`](inference/README.md) — PyTorch implementation of PAIRS (`pairs_bbtautau/`), CLI scripts and tests. Setup, the production command and a script overview are in its README; every script documents itself in its module docstring and `--help`.
- Design notes: [`inference/WeightedPAIRS.md`](inference/WeightedPAIRS.md), [`Importance.md`](Importance.md), [`MCPlan.md`](MCPlan.md), [`TODO.md`](TODO.md).

## Quick start

```bash
cd inference
uv sync
uv run pytest -q
uv run python run_pipeline.py --help
```

The CSV files and `loop_sm_hh` / MadGraph outputs are not tracked in git; generate the CSVs with the chain in `rivet/` and copy or symlink them into `inference/`.

## TODO

- [ ] **Locate the missing HH MadGraph cards.** `rivet/HH.MG` (and `rivet/HH-kl5.MG`) copy `HH_reweight_card.dat` and `HH_madspin_card.dat` into the process `Cards/`, but neither card is tracked in git or present in the working tree. They were previously named `HH-rw_reweight_card.dat` / `HH-rw_madspin_card.dat`. Find or recreate them and commit them (see [`rivet/README.md`](rivet/README.md) and [`MCPlan.md`](MCPlan.md)).
