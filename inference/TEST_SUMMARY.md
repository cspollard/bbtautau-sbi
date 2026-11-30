# Tests

`tests/test_pairs.py` holds the unit and smoke tests, all on small synthetic data. Run them with:

```bash
cd inference
uv run pytest -q
```

The test names describe what each checks; list them with `uv run pytest --collect-only -q`. They cover:

- **Physics:** exact quadratic kappa_lambda reweighting, CSV weight columns selected by header name, Poisson MC-weight bootstrap variance, nuisance models (log-normal rates, JES/TES/JER shape).
- **Data:** 2b+2tau tag-count selection, `n_gen` handling, weight normalisation and split yield preservation.
- **Models:** rational-quadratic spline invertibility and Jacobians, permutation invariance and the N=0 edge case, logit-mu and uniform-base flow heads (bounds, normalisation, checkpoint round-trip).
- **Stages and benchmarks:** an end-to-end Stage 1 -> 3 -> evaluation smoke run, importance-weighted and custom-importance-sampler Stage 1, rate-only / binned / NRE-oracle baselines, the binned-classifier nuisance model, and Z0 calibration with upper limits.

Past-run configurations and numbers formerly listed here are in [`../findings/archive-earlier-results.md`](../findings/archive-earlier-results.md).
