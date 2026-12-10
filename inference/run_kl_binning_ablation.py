"""Binning ablation for the nuisance-marginalised binned fit: calibrated 68% kl-interval length at mu = 1.

Same belt procedure as run_kl_belt_cmp.py with prior-drawn nuisances only and PAIRS omitted. One shared set of
toys (TEST pool for the belt, VAL pool for validation) is scored with six binned-fit configurations
(requested bins, background-MC-error merge, min expected events per bin):
  5 / 10 / 25 / 50 requested bins with merging (3 / 5 / 8 / 13 effective bins),
  25 and 50 requested bins without MC-error merging (18 and 50 effective bins).
Tests whether the choice of binning in ln(1 + (S/B) p_s/p_b) limits the baseline. True kl: -3, -2, -1, 0, 1, 2, 3
(68% sets only).

Requires (inputs):
  <output-dir>/checkpoints/config.json and stage3_best.pt  (the trained PAIRS run; written by run_pipeline.py; the
      results in findings/2026-12-09-kl-belt-intervals.md use outputs/mu15_lr3) and the cached MC processes of its data config.
  The legacy NominalClassifier (the "nominal-only classifier": SM-trained score) is trained in-process, ~60 s,
  seed 321 (--seed); it is not saved, so reruns retrain it (MPS training need not be bit-for-bit reproducible).

Outputs (<output-dir>/kl_binning_ablation/):
  ablation.json   per configuration: effective number of bins, per-kl set length and coverage, means
Defaults: --n-cal 400, --n-val 300, --n-draws 256. Runtime ~6 min on MPS (measured: 361 s).
Note: the same 25-bin configuration gave a mean length of 4.68 here and 5.82 in run_kl_belt_cmp.py (different
toys and toy counts), i.e. run-to-run noise of about 1 in length.

Example: cd inference && uv run python run_kl_binning_ablation.py --device mps --output-dir outputs/mu15_lr3 > outputs/mu15_lr3/kl_binning_ablation.log
Finding: findings/2026-12-09-kl-belt-intervals.md
"""
from __future__ import annotations

import argparse, json, time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import run_z0_map as zm
from run_kl_belt import hpd_level
from pairs_bbtautau.benchmarks import BinnedClassifierNuisanceModel, make_theta_grid, sample_full_test_sets, get_nominal_scorer
from pairs_bbtautau.config import PairsConfig, resolve_device, seed_everything
from pairs_bbtautau.data import build_splits, load_or_build_process_cache
from pairs_bbtautau.physics import ProcessSampler, StatOnlyNuisanceModel, UniformPrior2D, build_nuisance_model
from pairs_bbtautau.stages import _embed_split, load_checkpoint
from run_binned_classifier import _pairs_logpost_grid
from run_z0_comparison import counts_for, per_set_sums

LEVELS = (0.68, 0.95)
KL_TRUE = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
METHODS = ["pairs", "binned_marg", "binned_nom"]
LAB = {"pairs": "PAIRS", "binned_marg": "binned (marginalised)", "binned_nom": "binned (nominal templates)"}
COL = {"pairs": "C0", "binned_marg": "C1", "binned_nom": "C2"}



CONFIGS = {  # name: (n_bins, max_bkg_mc_rel_err or None, min_sb_per_bin)
    "5 bins": (5, 0.2, 0.5), "10 bins": (10, 0.2, 0.5), "25 bins (used)": (25, 0.2, 0.5),
    "50 bins": (50, 0.2, 0.5), "25 bins, no MC-err merge": (25, None, 0.5), "50 bins, no MC-err merge": (50, None, 0.0),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, default=Path("outputs/mu15_lr3"))
    ap.add_argument("--n-cal", type=int, default=400)
    ap.add_argument("--n-val", type=int, default=300)
    ap.add_argument("--n-draws", type=int, default=256)
    ap.add_argument("--group", type=int, default=10)
    ap.add_argument("--seed", type=int, default=321)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    t0 = time.time()
    seed_everything(a.seed)
    device = resolve_device(a.device)
    cfg = PairsConfig.load_json(a.output_dir / "checkpoints" / "config.json")
    cfg.output_dir = a.output_dir
    out = a.output_dir / "kl_binning_ablation"
    out.mkdir(exist_ok=True)
    prior = UniformPrior2D(cfg.prior)
    splits, fstats = build_splits(load_or_build_process_cache(cfg.data), cfg.data)
    nuis = build_nuisance_model(cfg.nuisance)
    sig = cfg.nuisance.log_sigmas
    clf, _ = get_nominal_scorer(None, splits["train_s1"], splits["val"], cfg.model, device, hh_k_factor=cfg.data.hh_k_factor,
                                epochs=30, batches_per_epoch=150, patience=10, seed=a.seed)
    tmpl_marg = ProcessSampler(splits["train_s3"], nuis, hh_k_factor=cfg.data.hh_k_factor, feature_stats=fstats)
    models = {}
    for name, (nb, err, msb) in CONFIGS.items():
        models[name] = BinnedClassifierNuisanceModel(clf, tmpl_marg, fstats, nuis, device, n_nuis_samples=a.n_draws,
                                                     n_bins=nb, min_sb_per_bin=msb, max_bkg_mc_rel_err=err, seed=a.seed)
        print(f"[abl] {name}: {len(models[name].bin_edges) - 1} bins after merging", flush=True)
    pools = {}
    for pn in ("test", "val"):
        logit = {q: clf.score_pool(pool, device).astype(np.float64) for q, pool in splits[pn].processes.items()}
        fy = {name: {q: bm.transform_scores(l) for q, l in logit.items()} for name, bm in models.items()}
        pools[pn] = (ProcessSampler(splits[pn], nuis, hh_k_factor=cfg.data.hh_k_factor), fy)
    _, kl_grid, _ = make_theta_grid(prior, n_mu=3, n_kl=61)
    dk = float(kl_grid[1] - kl_grid[0])
    mu1 = np.array([1.0])
    ix = lambda k: int(np.argmin(np.abs(kl_grid - k)))  # noqa: E731
    print(f"[abl] setup {time.time()-t0:.0f}s", flush=True)

    def toys(pool, kl, n, rng):
        base, fy = pools[pool]
        lps = {m: [] for m in CONFIGS}
        for g in range(0, n, a.group):
            mm = min(a.group, n - g)
            psi = {p: float(np.exp(s * rng.normal())) for p, s in sig.items() if s > 0}
            ds = sample_full_test_sets(zm.with_psi(base, psi), prior, fstats, 0, rng, fixed_theta=np.tile([1.0, kl], (mm, 1)))
            for name, bm in models.items():
                cnt = counts_for(ds, fy[name], bm.bin_edges)
                lps[name].append(bm.log_likelihood_grid(cnt, mu1, kl_grid, include_mc_stat=True)[:, 0, :])
        return {m: np.concatenate(v) for m, v in lps.items()}

    rng = np.random.default_rng(a.seed)
    hs = {m: [] for m in CONFIGS}
    for kl in KL_TRUE:
        tt = toys("test", kl, a.n_cal, rng)
        for m in CONFIGS:
            hs[m].append(hpd_level(tt[m])[:, ix(kl)])
        print(f"[abl] cal kl={kl:g} {time.time()-t0:.0f}s", flush=True)
    belt = {m: np.array([np.quantile(h, 0.68) for h in hs[m]]) for m in CONFIGS}
    res = {m: {"n_bins": len(models[m].bin_edges) - 1, "len": [], "cov": []} for m in CONFIGS}
    for kl in KL_TRUE:
        vv = toys("val", kl, a.n_val, rng)
        for m in CONFIGS:
            h = hpd_level(vv[m])
            ins = h <= np.interp(kl_grid, KL_TRUE, belt[m])[None, :]
            res[m]["len"].append(float(np.median(ins.sum(1) * dk)))
            res[m]["cov"].append(float(np.mean(ins[:, ix(kl)])))
        print(f"[abl] val kl={kl:g} {time.time()-t0:.0f}s", flush=True)
    for m in CONFIGS:
        res[m]["mean_len"] = float(np.mean(res[m]["len"])); res[m]["mean_cov"] = float(np.mean(res[m]["cov"]))
    (out / "ablation.json").write_text(json.dumps({"kl_true": KL_TRUE, "results": res}, indent=2))
    print(f"[abl] done {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
