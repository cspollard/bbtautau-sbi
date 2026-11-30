# Sample-level checks

Status: current.  

- **κλ weights are non-negative.** The combined HH κλ weights are never negative for κλ ∈ [−5, 10], so clamping makes no difference.
- **Weight columns are read by name.** `data.py` picks HH weight columns by their header name (`weight_kl<x>`), and any three κλ points fix the quadratic. Positional reads were a latent bug for the κλ=5 sample.
