"""Example kl posteriors and calibrated 68% intervals for a few datasets (PAIRS vs nominal-only-classifier fit).

Builds the ttbar+30% belt (TEST pool, --n-cal toys per true kl; same construction as run_kl_belt_shifts.py), then
draws N_EX = 3 datasets from the VAL pool at each true kl in {-2, 1, 3} (mu = 1, ttbar x1.3, other nuisances
nominal) and plots the conditional posterior of each dataset with its calibrated 68% set shaded. Rows: PAIRS,
nominal-only classifier (binned_marg). The datasets are the first draws of the seeded generator, not selected.

Requires (inputs):
  <output-dir>/checkpoints/config.json and stage3_best.pt  (the trained PAIRS run; written by run_pipeline.py; the
      results in findings/2026-12-09-kl-belt-intervals.md use outputs/mu15_lr3) and the cached MC processes of its data config.
  The legacy NominalClassifier (the "nominal-only classifier": SM-trained score) is trained in-process, ~60 s,
  seed 321 (--seed); it is not saved, so reruns retrain it (MPS training need not be bit-for-bit reproducible).

Outputs (<output-dir>/kl_examples/):
  kl_examples.png   2 x 3 grid of example posteriors (no data file is written)
Defaults: --n-cal 300 (the belt is therefore noisier than in run_kl_belt_shifts.py), --n-draws 256.
Runtime ~3 min on MPS (measured: 175 s).

Example: cd inference && uv run python run_kl_examples.py --device mps --output-dir outputs/mu15_lr3 > outputs/mu15_lr3/kl_examples.log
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
MODES = {"ttbar+30%": {"top": 1.3}}
EX_KL = [-2.0, 1.0, 3.0]
N_EX = 3
METHODS = ["pairs", "binned_marg"]
LAB = {"pairs": "PAIRS", "binned_marg": "binned (marginalised)", "binned_nom": "binned (nominal templates)"}
COL = {"pairs": "C0", "binned_marg": "C1", "binned_nom": "C2"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, default=Path("outputs/mu15_lr3"))
    ap.add_argument("--n-cal", type=int, default=300)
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
    out = a.output_dir / "kl_examples"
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
    mode = "ttbar+30%"
    hs = {m: [] for m in METHODS}
    for kl in KL_TRUE:
        tt = toys("test", kl, a.n_cal, mode, rng)
        for m in METHODS:
            hs[m].append(hpd_level(tt[m])[:, ix(kl)])
    belt = {m: np.interp(kl_grid, KL_TRUE, [np.quantile(h, 0.68) for h in hs[m]]) for m in METHODS}
    print(f"[ex] belt {time.time()-t0:.0f}s", flush=True)
    ex = {kl: toys("val", kl, N_EX, mode, rng) for kl in EX_KL}

    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(2, len(EX_KL), figsize=(11, 5.5), sharex=True, constrained_layout=True)
    cols = ["#0072B2", "#009E73", "#CC79A7"]
    rows = (("pairs", "PAIRS"), ("binned_marg", "Nominal-only classifier"))
    for r, (m, lab) in enumerate(rows):
        for c, kl in enumerate(EX_KL):
            ax = axs[r, c]
            lp = ex[kl][m]
            p = np.exp(lp - lp.max(1, keepdims=True)); p /= p.sum(1, keepdims=True) * dk
            h = hpd_level(lp)
            for j in range(N_EX):
                ins = h[j] <= belt[m]
                ax.plot(kl_grid, p[j], color=cols[j], lw=1.8)
                ax.fill_between(kl_grid, 0, p[j], where=ins, color=cols[j], alpha=0.18, step=None)
            ax.axvline(kl, color="crimson", ls="--", lw=1)
            ax.set_xlim(-5, 10)
            if c == 0: ax.set_ylabel(lab + "\nposterior density")
            if r == 0: ax.set_title(rf"true $\kappa_\lambda$ = {kl:g}")
    fig.supxlabel(r"Higgs self-interaction multiplier $\kappa_\lambda$")
    fig.suptitle(r"Example datasets: $\kappa_\lambda$ posterior and calibrated 68% interval (shaded), $t\bar t$ +30%")
    fig.savefig(out / "kl_examples.png", dpi=200, bbox_inches="tight")
    print(f"[ex] done {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
