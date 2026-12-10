"""kl posteriors with mu free, at mu = 1 truth, for chosen kl and a +30% ttbar shift: PAIRS vs binned fits.

NOT calibrated and not conditioned on mu: the kl marginal sums over the (mu, kl) grid (41 x 61, flat prior), which
mixes in the mu-kl yield degeneracy. Kept as the first exploratory comparison; the calibrated, fixed-mu results are
in run_kl_belt*.py. Truths: kl in {-1, 1, 5, 8} x {nominal, ttbar x1.3}, --n-sets datasets each (default 20).
Methods: pairs (flow), binned_nom, binned_marg (--n-draws prior draws). Reports the median 68% width and the
coverage of the true kl by the central 68% interval, and plots the mean posterior over datasets.

Requires (inputs):
  <output-dir>/checkpoints/config.json and stage3_best.pt  (the trained PAIRS run; written by run_pipeline.py; the
      results in findings/2026-12-09-kl-belt-intervals.md use outputs/mu15_lr3) and the cached MC processes of its data config.
  The legacy NominalClassifier (the "nominal-only classifier": SM-trained score) is trained in-process, ~60 s,
  seed 321 (--seed); it is not saved, so reruns retrain it (MPS training need not be bit-for-bit reproducible).

Outputs (<output-dir>/kl_posteriors/):
  kl_posteriors.npz   kl grid and the per-dataset kl-marginal densities, per configuration and method
  kl_posteriors.json  median 68% width and coverage per configuration and method
  kl_posteriors.png   mean posteriors, 2 x 4 grid
Runtime ~2 min on MPS (measured: 102 s). With 20 sets, coverage values have an uncertainty of about +-0.1.

Example: cd inference && uv run python run_kl_posteriors.py --device mps --output-dir outputs/mu15_lr3 > outputs/mu15_lr3/kl_posteriors.log
Finding: findings/2026-12-09-kl-belt-intervals.md (only mentioned as the uncalibrated mu-free comparison)
"""
from __future__ import annotations

import argparse, json, time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import logsumexp

import run_z0_map as zm
from pairs_bbtautau.benchmarks import BinnedClassifierNuisanceModel, make_theta_grid, sample_full_test_sets, get_nominal_scorer
from pairs_bbtautau.config import PairsConfig, resolve_device, seed_everything
from pairs_bbtautau.data import build_splits, load_or_build_process_cache
from pairs_bbtautau.physics import ProcessSampler, StatOnlyNuisanceModel, UniformPrior2D, build_nuisance_model
from pairs_bbtautau.stages import _embed_split, load_checkpoint
from run_binned_classifier import _pairs_logpost_grid
from run_z0_comparison import counts_for, per_set_sums

KLS = [-1.0, 1.0, 5.0, 8.0]
CONFIGS = {"nominal": {}, "ttbar +30%": {"top": 1.3}}
LAB = {"pairs": "PAIRS", "binned_nom": "binned (nominal templates)", "binned_marg": "binned (marginalised)"}
COL = {"pairs": "C0", "binned_nom": "C2", "binned_marg": "C1"}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=Path, default=Path("outputs/mu15_lr3"))
    p.add_argument("--n-sets", type=int, default=20)
    p.add_argument("--n-draws", type=int, default=256, help="Prior draws for the binned nuisance marginalisation.")
    p.add_argument("--seed", type=int, default=321)
    p.add_argument("--device", default="auto")
    p.add_argument("--chunk", type=int, default=5)
    a = p.parse_args()
    t0 = time.time()
    seed_everything(a.seed)
    device = resolve_device(a.device)
    cfg = PairsConfig.load_json(a.output_dir / "checkpoints" / "config.json")
    cfg.output_dir = a.output_dir
    out = a.output_dir / "kl_posteriors"
    out.mkdir(exist_ok=True)
    prior = UniformPrior2D(cfg.prior)
    processes = load_or_build_process_cache(cfg.data)
    splits, fstats = build_splits(processes, cfg.data)
    model, _ = load_checkpoint(a.output_dir / "checkpoints" / "stage3_best.pt", cfg, prior, device)
    model.eval()
    emb = _embed_split(model, splits["test"], device=device, batch_size=2048)
    clf, _ = get_nominal_scorer(None, splits["train_s1"], splits["val"], cfg.model, device,
                                hh_k_factor=cfg.data.hh_k_factor, epochs=30, batches_per_epoch=150, patience=10, seed=a.seed)
    tmpl_stat = ProcessSampler(splits["train_s3"], StatOnlyNuisanceModel(), hh_k_factor=cfg.data.hh_k_factor, feature_stats=fstats)
    nuis = build_nuisance_model(cfg.nuisance)
    tmpl_marg = ProcessSampler(splits["train_s3"], nuis, hh_k_factor=cfg.data.hh_k_factor, feature_stats=fstats)
    kw = dict(n_bins=25, min_sb_per_bin=0.5, max_bkg_mc_rel_err=0.2, seed=a.seed)
    b_nom = BinnedClassifierNuisanceModel(clf, tmpl_stat, fstats, StatOnlyNuisanceModel(), device, n_nuis_samples=1, **kw)
    b_marg = BinnedClassifierNuisanceModel(clf, tmpl_marg, fstats, nuis, device, n_nuis_samples=a.n_draws, **kw)
    f_yield = {q: b_nom.transform_scores(clf.score_pool(pool, device).astype(np.float64)) for q, pool in splits["test"].processes.items()}
    mu_grid, kl_grid, _ = make_theta_grid(prior, n_mu=41, n_kl=61)
    base = ProcessSampler(splits["test"], nuis, hh_k_factor=cfg.data.hh_k_factor)
    print(f"[klpost] setup {time.time()-t0:.0f}s", flush=True)

    def kl_marg(lg):  # (n, mu, kl) log-post -> normalised kl density (n, kl)
        m = logsumexp(lg, axis=1)
        m = m - logsumexp(m, axis=1, keepdims=True)
        return np.exp(m) / np.gradient(kl_grid)[None, :]

    rng = np.random.default_rng(a.seed)
    res, summ = {}, {}
    for cname, psi in CONFIGS.items():
        smp = zm.with_psi(base, psi)
        for kl in KLS:
            t1 = time.time()
            ds = sample_full_test_sets(smp, prior, fstats, 0, rng, fixed_theta=np.tile([1.0, kl], (a.n_sets, 1)))
            n_ev = ds.n_events.astype(np.float64)
            cnt = counts_for(ds, f_yield, b_nom.bin_edges)
            g = {k: np.concatenate([bm.log_likelihood_grid(cnt[c:c+a.chunk], mu_grid, kl_grid, include_mc_stat=True)
                                    for c in range(0, len(cnt), a.chunk)]) for k, bm in (("binned_nom", b_nom), ("binned_marg", b_marg))}
            tb = (per_set_sums(ds, emb) / np.maximum(n_ev, 1.0)[:, None]).astype(np.float32)
            g["pairs"] = _pairs_logpost_grid(model, tb, ds.n_events, mu_grid, kl_grid, device)
            for k, lg in g.items():
                d = kl_marg(lg)
                res[f"{cname}/kl={kl:g}/{k}"] = d
                cdf = np.cumsum(d * np.gradient(kl_grid)[None, :], axis=1)
                lo = np.array([np.interp(0.16, c, kl_grid) for c in cdf]); hi = np.array([np.interp(0.84, c, kl_grid) for c in cdf])
                summ[f"{cname}/kl={kl:g}/{k}"] = {"w68_median": float(np.median(hi - lo)), "cov68": float(np.mean((lo <= kl) & (kl <= hi)))}
            print(f"[klpost] {cname} kl={kl:g}: N<>={n_ev.mean():.0f} {time.time()-t1:.0f}s", flush=True)
    np.savez_compressed(out / "kl_posteriors.npz", kl_grid=kl_grid, **{k.replace("/", "|"): v for k, v in res.items()})
    (out / "kl_posteriors.json").write_text(json.dumps(summ, indent=2))

    fig, axes = plt.subplots(len(CONFIGS), len(KLS), figsize=(4 * len(KLS), 3.3 * len(CONFIGS)), sharex=True, squeeze=False)
    for i, cname in enumerate(CONFIGS):
        for j, kl in enumerate(KLS):
            ax = axes[i, j]
            for k in LAB:
                d = res[f"{cname}/kl={kl:g}/{k}"]
                ax.plot(kl_grid, d.mean(0), color=COL[k], lw=2, label=LAB[k] if (i, j) == (0, 0) else None)
                if k == "pairs":
                    for s in range(min(5, len(d))):
                        ax.plot(kl_grid, d[s], color=COL[k], lw=0.6, alpha=0.4)
            ax.axvline(kl, color="crimson", ls="--", lw=1)
            ax.set_title(f"true $\\kappa_\\lambda$={kl:g}, {cname}", fontsize=10)
            if j == 0: ax.set_ylabel("posterior density")
            if i == len(CONFIGS) - 1: ax.set_xlabel(r"$\kappa_\lambda$")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(r"$\kappa_\lambda$ posterior at $\mu_{HH}=1$ (thick: mean over sets; thin: individual PAIRS sets)")
    fig.tight_layout()
    fig.savefig(out / "kl_posteriors.png", dpi=150)
    print(f"[klpost] done {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
