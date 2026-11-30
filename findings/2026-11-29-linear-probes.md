# 2026-11-29: does N·T̄ contain the binned fit's information? (linear probes)

Status: partly superseded. The embedding/head split (≈ 0.55 / ≈ 0.45) holds for mu30 and prod_s23 only; the embedding gap closed in [mu15-long](2026-11-30-stage1-mu15-long.md).  
Runs: `mu30`, `prod_s23`; Code: `run_probe_sufficiency.py`, `run_z0_comparison.py`.

**Question.** Is the PAIRS power gap (Z0 ≈ 1.1 against ≈ 2.1 for the binned fit) caused by the embedding or by the Stage 3 flow head?

**Method.** `inference/run_probe_sufficiency.py`:
- Ridge probes are fitted on [N·T̄, N, 1] using `train_s3` sets.
- They are evaluated on the test split with an empirical null, at nominal nuisances, using 4000 null sets and 2000 SM sets.
- The binned fit's per-event score is ln(1+(s/b)·p_s/p_b). It is summed over the set as S_yield, or histogrammed into its 17 bin counts.
- `lin_emb` and `lin_counts` are the best linear discriminants, from a ridge regression of the label μ ∈ {0,1} on discovery-regime sets, built from N·T̄ and from the binned counts respectively.

**Held-out Pearson r with S_yield:**

| Probe | mu30 | prod_s23 |
|---|---|---|
| Fitted on θ ~ prior | 0.993 | 0.994 |
| Same probe, on discovery-regime sets | 0.64 | 0.66 |
| Fitted on discovery-regime sets (μ = 0 or SM) | 0.74 | 0.72 |

The r ≈ 0.99 over the prior is inflated by the spread of μ and N across the prior.

**Calibrated Z0, SM point, nominal nuisances:**

| | mu30 | prod_s23 |
|---|---|---|
| `lin_counts`, best linear read-out of the binned counts | 2.11 | 2.11 |
| binned fit (from `run_z0_comparison.py`) | 2.09 | 2.09 |
| S_yield | 1.60 | 1.60 |
| `probe_yield_local`, N·T̄ → S_yield | 1.62 | 1.53 |
| `lin_emb`, best linear read-out of N·T̄ | 1.56 | 1.54 |
| PAIRS posterior (from `run_z0_comparison.py`) | 1.11 | 1.08 |
| S_raw | 0.93 | 0.93 |

**Conclusions.** Information is lost in two places, about equally:
- **The flow head loses ≈ 0.45 in Z0.** A linear read-out of N·T̄ reaches 1.55, but the posterior on μ reaches only 1.1.
- **The embedding loses ≈ 0.55 against the binned counts** (1.55 against 2.11). It roughly matches S_yield but not the full histogram.
- **S_yield is not the best linear summary of the counts** (1.60 against 2.11), so ln(1+(s/b)r) is not the most powerful per-event weight at μ = 1.
- The Stage 1 μ range does not change any of this.

Results are in `inference/outputs/{mu30,prod_s23}/probe_sufficiency/probe_sufficiency.json` (local only).
