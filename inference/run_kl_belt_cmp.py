"""PAIRS vs binned fits: Neyman-calibrated kl intervals at mu = 1, true kl in [-3, 3] (8 points).

Same belt construction as run_kl_belt.py (HPD-level of the truth, per-true-kl quantile over TEST-pool toys,
validation on the VAL pool), applied to three statistics scored on the same toys:
  pairs         PAIRS flow posterior on the mu = 1 line;
  binned_marg   binned likelihood marginalised over --n-draws prior draws of the rate nuisances;
  binned_nom    binned likelihood with nominal templates (no nuisance treatment).
Binned fit: nominal-only classifier, 25 requested bins in ln(1 + (S/B) p_s/p_b) merged to 8 (>= 0.5 expected
events, <= 20% background MC error), MC-stat Gamma-Poisson likelihood.
Nuisance settings: "prior" and "ttbar30" (as in run_kl_belt.py); each data setting is validated against the prior
belt and the ttbar+30% belt. True kl: -3, -2, -1, 0, 1, 2, 2.4, 3. Levels 0.68, 0.95.

Requires (inputs):
  <output-dir>/checkpoints/config.json and stage3_best.pt  (the trained PAIRS run; written by run_pipeline.py; the
      results in findings/2026-12-09-kl-belt-intervals.md use outputs/mu15_lr3) and the cached MC processes of its data config.
  The legacy NominalClassifier (the "nominal-only classifier": SM-trained score) is trained in-process, ~60 s,
  seed 321 (--seed); it is not saved, so reruns retrain it (MPS training need not be bit-for-bit reproducible).

Outputs (<output-dir>/kl_belt_cmp/):
  kl_belt_cmp.json   validation coverage / median set length per (data setting, true kl, method, level, belt)
  kl_belt_cmp.png    length and coverage panels
Defaults: --n-cal 600, --n-val 400, --n-draws 256. Runtime ~12 min on MPS (measured: 718 s).

Example: cd inference && uv run python run_kl_belt_cmp.py --device mps --output-dir outputs/mu15_lr3 > outputs/mu15_lr3/kl_belt_cmp.log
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
KL_TRUE = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 2.4, 3.0]
METHODS = ["pairs", "binned_marg", "binned_nom"]
LAB = {"pairs": "PAIRS", "binned_marg": "binned (marginalised)", "binned_nom": "binned (nominal templates)"}
COL = {"pairs": "C0", "binned_marg": "C1", "binned_nom": "C2"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, default=Path("outputs/mu15_lr3"))
    ap.add_argument("--n-cal", type=int, default=600)
    ap.add_argument("--n-val", type=int, default=400)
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
    out = a.output_dir / "kl_belt_cmp"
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
            psi = {p: float(np.exp(s * rng.normal())) for p, s in sig.items() if s > 0} if mode == "prior" else {"top": 1.3}
            ds = sample_full_test_sets(zm.with_psi(base, psi), prior, fstats, 0, rng, fixed_theta=np.tile([1.0, kl], (mm, 1)))
            tb = (per_set_sums(ds, emb) / np.maximum(ds.n_events.astype(np.float64), 1.0)[:, None]).astype(np.float32)
            lps["pairs"].append(_pairs_logpost_grid(model, tb, ds.n_events, mu1, kl_grid, device, batch_size=64)[:, 0, :])
            cnt = counts_for(ds, fy, b_nom.bin_edges)
            lps["binned_nom"].append(b_nom.log_likelihood_grid(cnt, mu1, kl_grid, include_mc_stat=True)[:, 0, :])
            lps["binned_marg"].append(b_marg.log_likelihood_grid(cnt, mu1, kl_grid, include_mc_stat=True)[:, 0, :])
        return {m: np.concatenate(v) for m, v in lps.items()}

    rng = np.random.default_rng(a.seed)
    belts = {}
    for mode in ("prior", "ttbar30"):
        hs = {m: [] for m in METHODS}
        for kl in KL_TRUE:
            tt = toys("test", kl, a.n_cal, mode, rng)
            for m in METHODS:
                hs[m].append(hpd_level(tt[m])[:, ix(kl)])
        belts[mode] = {m: {lv: np.array([np.quantile(h, lv) for h in hs[m]]) for lv in LEVELS} for m in METHODS}
        print(f"[cmp] belt '{mode}' {time.time()-t0:.0f}s", flush=True)

    res = {}
    for dmode in ("prior", "ttbar30"):
        for kl in KL_TRUE:
            vv = toys("val", kl, a.n_val, dmode, rng)
            for m in METHODS:
                h = hpd_level(vv[m])
                for lv in LEVELS:
                    r = {"uncal": {"cov": float(np.mean(h[:, ix(kl)] <= lv)), "width": float(np.median((h <= lv).sum(1) * dk))}}
                    for bm in ("prior", "ttbar30"):
                        ac = np.interp(kl_grid, KL_TRUE, belts[bm][m][lv])
                        ins = h <= ac[None, :]
                        r[f"belt_{bm}"] = {"cov": float(np.mean(ins[:, ix(kl)])), "width": float(np.median(ins.sum(1) * dk))}
                    res[f"{dmode}/{kl:g}/{m}/{lv}"] = r
        print(f"[cmp] validated '{dmode}' {time.time()-t0:.0f}s", flush=True)
    (out / "kl_belt_cmp.json").write_text(json.dumps({"kl_true": KL_TRUE, "levels": LEVELS, "validation": res}, indent=2))

    fig, ax = plt.subplots(2, 3, figsize=(15, 7), sharex=True)
    for j, (dmode, bm, tit) in enumerate((("prior", "belt_prior", "nuisances ~ prior (belt: prior)"),
                                          ("ttbar30", "belt_prior", "data ttbar +30%, nuisance-unaware belt (prior)"),
                                          ("ttbar30", "belt_ttbar30", "data ttbar +30%, belt calibrated at ttbar +30%"))):
        for m in METHODS:
            wid = [res[f"{dmode}/{k:g}/{m}/0.68"][bm]["width"] for k in KL_TRUE]
            cov = [res[f"{dmode}/{k:g}/{m}/0.68"][bm]["cov"] for k in KL_TRUE]
            ax[0, j].plot(KL_TRUE, wid, "o-", color=COL[m], label=LAB[m])
            ax[1, j].plot(KL_TRUE, cov, "o-", color=COL[m])
        ax[0, j].set_title(tit, fontsize=9); ax[0, j].set_ylabel("median length of 68% set")
        ax[1, j].axhline(0.68, color="k", ls="--", lw=1); ax[1, j].set_ylim(0, 1.02)
        ax[1, j].set_ylabel("coverage of 68% set (val pool)"); ax[1, j].set_xlabel(r"true $\kappa_\lambda$ ($\mu_{HH}=1$)")
    ax[0, 0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "kl_belt_cmp.png", dpi=150)
    print(f"[cmp] done {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
