"""PAIRS vs binned (nominal-only classifier): calibrated 68%/95% kl intervals at mu = 1 for fixed +30% shifts.

Modes: nominal; ttbar +30%; DYbb +30% (others nominal). Belt calibrated at the same mode (test pool), validated on the val pool.
Outputs: <output-dir>/kl_belt_shifts/kl_belt_shifts.json

Original docstring:

Same belt construction as run_kl_belt.py (HPD-level of the truth, per-kl_true quantile over toys), applied to
three statistics: PAIRS (flow), binned_marg (nuisance-marginalised over R prior draws), binned_nom (nominal templates).
Calibration toys on the TEST pool, validation toys on the VAL pool. Nuisances: (prior) drawn from the prior; (ttbar30) ttbar +30%.
Outputs (<output-dir>/kl_belt_cmp/): kl_belt_cmp.json, kl_belt_cmp.png

Example: cd inference && uv run python run_kl_belt_cmp.py --device mps --output-dir outputs/mu15_lr3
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
MODES = {"nominal": {}, "ttbar+30%": {"top": 1.3}, "DY+30%": {"DYbb": 1.3}}
METHODS = ["pairs", "binned_marg"]
LAB = {"pairs": "PAIRS", "binned_marg": "binned (marginalised)", "binned_nom": "binned (nominal templates)"}
COL = {"pairs": "C0", "binned_marg": "C1", "binned_nom": "C2"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, default=Path("outputs/mu15_lr3"))
    ap.add_argument("--n-cal", type=int, default=800)
    ap.add_argument("--n-val", type=int, default=500)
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
    out = a.output_dir / "kl_belt_shifts"
    out.mkdir(exist_ok=True)
    prior = UniformPrior2D(cfg.prior)
    splits, fstats = build_splits(load_or_build_process_cache(cfg.data), cfg.data)
    model, _ = load_checkpoint(a.output_dir / "checkpoints" / "stage3_best.pt", cfg, prior, device)
    model.eval()
    nuis = build_nuisance_model(cfg.nuisance)
    sig = cfg.nuisance.log_sigmas
    clf, _ = get_nominal_scorer(None, splits["train_s1"], splits["val"], cfg.model, device, hh_k_factor=cfg.data.hh_k_factor,
                                epochs=30, batches_per_epoch=150, patience=10, seed=a.seed)
    tmpl_stat = ProcessSampler(splits["train_s3"], StatOnlyNuisanceModel(), hh_k_factor=cfg.data.hh_k_factor, feature_stats=fstats)
    tmpl_marg = ProcessSampler(splits["train_s3"], nuis, hh_k_factor=cfg.data.hh_k_factor, feature_stats=fstats)
    kw = dict(n_bins=25, min_sb_per_bin=0.5, max_bkg_mc_rel_err=0.2, seed=a.seed)
    b_nom = BinnedClassifierNuisanceModel(clf, tmpl_stat, fstats, StatOnlyNuisanceModel(), device, n_nuis_samples=1, **kw)
    b_marg = BinnedClassifierNuisanceModel(clf, tmpl_marg, fstats, nuis, device, n_nuis_samples=a.n_draws, **kw)
    pools = {}
    for name in ("test", "val"):
        emb = _embed_split(model, splits[name], device=device, batch_size=2048)
        fy = {q: b_nom.transform_scores(clf.score_pool(pool, device).astype(np.float64)) for q, pool in splits[name].processes.items()}
        pools[name] = (ProcessSampler(splits[name], nuis, hh_k_factor=cfg.data.hh_k_factor), emb, fy)
    _, kl_grid, _ = make_theta_grid(prior, n_mu=3, n_kl=61)
    dk = float(kl_grid[1] - kl_grid[0])
    mu1 = np.array([1.0])
    ix = lambda k: int(np.argmin(np.abs(kl_grid - k)))  # noqa: E731
    print(f"[cmp] setup {time.time()-t0:.0f}s", flush=True)

    def toys(pool, kl, n, mode, rng):
        base, emb, fy = pools[pool]
        lps = {m: [] for m in METHODS}
        for g in range(0, n, a.group):
            mm = min(a.group, n - g)
            psi = MODES[mode]
            ds = sample_full_test_sets(zm.with_psi(base, psi), prior, fstats, 0, rng, fixed_theta=np.tile([1.0, kl], (mm, 1)))
            tb = (per_set_sums(ds, emb) / np.maximum(ds.n_events.astype(np.float64), 1.0)[:, None]).astype(np.float32)
            lps["pairs"].append(_pairs_logpost_grid(model, tb, ds.n_events, mu1, kl_grid, device, batch_size=64)[:, 0, :])
            cnt = counts_for(ds, fy, b_nom.bin_edges)
            lps["binned_marg"].append(b_marg.log_likelihood_grid(cnt, mu1, kl_grid, include_mc_stat=True)[:, 0, :])
        return {m: np.concatenate(v) for m, v in lps.items()}

    rng = np.random.default_rng(a.seed)
    belts = {}
    for mode in MODES:
        hs = {m: [] for m in METHODS}
        for kl in KL_TRUE:
            tt = toys("test", kl, a.n_cal, mode, rng)
            for m in METHODS:
                hs[m].append(hpd_level(tt[m])[:, ix(kl)])
        belts[mode] = {m: {lv: np.array([np.quantile(h, lv) for h in hs[m]]) for lv in LEVELS} for m in METHODS}
        print(f"[cmp] belt '{mode}' {time.time()-t0:.0f}s", flush=True)

    res = {}
    for dmode in MODES:
        for kl in KL_TRUE:
            vv = toys("val", kl, a.n_val, dmode, rng)
            for m in METHODS:
                h = hpd_level(vv[m])
                for lv in LEVELS:
                    ac = np.interp(kl_grid, KL_TRUE, belts[dmode][m][lv])
                    ins = h <= ac[None, :]
                    res[f"{dmode}/{kl:g}/{m}/{lv}"] = {"cov": float(np.mean(ins[:, ix(kl)])), "width": float(np.median(ins.sum(1) * dk)),
                                                      "uncal_cov": float(np.mean(h[:, ix(kl)] <= lv))}
        print(f"[cmp] validated '{dmode}' {time.time()-t0:.0f}s", flush=True)
    (out / "kl_belt_shifts.json").write_text(json.dumps({"kl_true": KL_TRUE, "levels": LEVELS, "validation": res}, indent=2))
    print(f"[cmp] done {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
