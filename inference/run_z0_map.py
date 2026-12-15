"""Calibrated discovery significance Z0 away from the SM point and the nominal nuisances.

Purpose
-------
``run_z0_comparison.py`` measures power only at the true point (mu, kl) = (1, 1). This script
maps the median calibrated Z0 of the analysis statistics over

  * the true signal point, at nominal nuisances: mu scan at kl = 1, and kl scan at mu = 1;
  * the true nuisance point, at the SM: rate shifts larger than the +-1 sigma already covered
    by ``run_z0_comparison.py`` (+-2 sigma single-process shifts, coherent all-background shifts);

and adds a calibration an analysis could actually use:

  naive      null (mu=0) sets at the NOMINAL nuisance point;
  priorpred  null sets with the rate nuisances drawn from their prior, psi_p = exp(sigma_p z_p),
             z_p ~ N(0,1), independently per process (a prior-predictive / hybrid null);
  oracle     null sets at the true shifted point (pure power, not available to an analysis).

Statistics (larger = more signal-like):
  pairs        q0 from the kl-marginalised PAIRS posterior (the analysis statistic);
  binned_nom   binned ln(1+s/b) likelihood fit, templates at the nominal nuisance point (q0);
  binned_marg  same, templates marginalised over prior nuisance draws (q0);
  S_yield      unbinned classifier sum sum_i ln(1 + (s/b) p_s/p_b) (fixed SM weighting, no fit).

For the three fit statistics the same (mu, kl) grids also give, with a flat prior on the grid (the
binned likelihood is treated as a posterior the same way): the 95% upper limit on mu from mu=0
sets; the posterior median of mu, its central 68% interval width and the coverage of the true mu by
the central 68% / 95% intervals; the width of the 68% HPD set of the kl marginal and the
coverage of the true kl by the 68% / 95% HPD sets. The grid is coarse (41 x 31 by default: steps
0.25 in mu and 0.5 in kl); mu quantiles interpolate the CDF, kl HPD membership interpolates the density.

p-values are empirical and tie-randomised (as in ``run_z0_comparison.py``). When fewer than
``--tail-min`` null sets lie above an observation, the p-value comes from an exponential fit to
the null tail above its (1 - tail_frac) quantile, P(t > x) = tail_frac * exp(-(x - x0)/lambda),
with lambda the mean excess. For q0 (asymptotically ~chi2_1/2) this is mildly conservative;
values that use it are counted in ``tail_frac_used`` in the json.

Outputs (<output-dir>/z0_map/): z0_map.json, stats.npz, z0_map.png

--reference PATH loads a pretrained ReferenceRatioEnsemble (kl=1 scorer) instead of training the legacy
classifier; recorded as _meta.classifier.

Example
  cd inference && uv run python run_z0_map.py --device mps --output-dir outputs/mu15_lr3
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

from pairs_bbtautau.benchmarks import (
    BinnedClassifierNuisanceModel,
    make_theta_grid,
    sample_full_test_sets,
    get_nominal_scorer,
)
from pairs_bbtautau.config import DEFAULT_INFERENCE_DIR, PairsConfig, resolve_device, seed_everything
from pairs_bbtautau.data import build_splits, load_or_build_process_cache
from pairs_bbtautau.metrics import compute_mu_upper_limits_and_q0
from pairs_bbtautau.physics import ProcessSampler, StatOnlyNuisanceModel, UniformPrior2D, build_nuisance_model
from pairs_bbtautau.stages import _embed_split, load_checkpoint
from run_binned_classifier import _mu_marginal_logp, _pairs_logpost_grid
from run_z0_comparison import counts_for, per_set_sums

STATS = ["pairs", "binned_marg", "binned_nom", "S_yield"]
MU_SCAN = [0.5, 1.0, 1.5, 2.0, 3.0]
KL_SCAN = [-3.0, -1.0, 0.0, 1.0, 2.4, 5.0, 8.0]
BKG = ("top", "DYbb", "ZH", "higgs")
NUIS_POINTS: dict[str, dict[str, float]] = {
    "nominal": {},
    "top+2s": {"top": 2.0},
    "top-2s": {"top": -2.0},
    "DYbb+2s": {"DYbb": 2.0},
    "DYbb-2s": {"DYbb": -2.0},
    "allbkg+1s": {b: 1.0 for b in BKG},
    "allbkg-1s": {b: -1.0 for b in BKG},
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_INFERENCE_DIR / "outputs" / "mu15_lr3")
    p.add_argument("--n-null-nominal", type=int, default=4000)
    p.add_argument("--n-null-priorpred", type=int, default=3000)
    p.add_argument("--n-priorpred-draws", type=int, default=150, help="Distinct nuisance draws in the prior-predictive null.")
    p.add_argument("--n-null-shift", type=int, default=1000, help="Oracle null sets per shifted nuisance point.")
    p.add_argument("--n-sig-scan", type=int, default=500, help="Signal sets per (mu, kl) scan point.")
    p.add_argument("--n-sig-nuis", type=int, default=600, help="SM sets per shifted nuisance point.")
    p.add_argument("--tail-min", type=int, default=20)
    p.add_argument("--tail-frac", type=float, default=0.05)
    p.add_argument("--n-bins", type=int, default=25)
    p.add_argument("--min-sb-per-bin", type=float, default=0.5)
    p.add_argument("--max-bkg-mc-rel-err", type=float, default=0.2,
                   help="Merge bins until the background template's relative MC stat error sqrt(sum w^2)/sum w is at most this (<= 0 disables).")
    p.add_argument("--n-nuis-samples", type=int, default=32)
    p.add_argument("--clf-epochs", type=int, default=30)
    p.add_argument("--clf-batches", type=int, default=150)
    p.add_argument("--clf-patience", type=int, default=10)
    p.add_argument("--n-mu-grid", type=int, default=41)
    p.add_argument("--n-kl-grid", type=int, default=31)
    p.add_argument("--chunk", type=int, default=10)
    p.add_argument("--scale", type=float, default=1.0, help="Multiply all set counts (smoke tests).")
    p.add_argument("--nuis-config", type=Path, default=None, help="config.json whose nuisance section defines the toy/baseline nuisances")
    p.add_argument("--seed", type=int, default=321)
    p.add_argument("--reference", type=Path, default=None,
                   help="Pretrained ReferenceRatioEnsemble file (pairs_bbtautau/reference_ratio.py); if given, use its kl=1 scorer instead of training the legacy NominalClassifier.")
    p.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    return p.parse_args()


def with_psi(base: ProcessSampler, psi: dict[str, float]) -> ProcessSampler:
    """Shallow copy of ``base`` whose Poisson yields are scaled by the rate multipliers ``psi``."""
    smp = copy.copy(base)
    smp.bkg_yields = {b: y * psi.get(b, 1.0) for b, y in base.bkg_yields.items()}
    orig = base.hh_expected_yield
    smp.hh_expected_yield = lambda mu, kl, _psi=None: orig(mu, kl, psi)  # type: ignore[method-assign]
    return smp


def z_tail(obs: np.ndarray, null: np.ndarray, rng: np.random.Generator, tail_min: int, tail_frac: float):
    """Empirical tie-randomised Z, with an exponential null-tail fit where the null runs out."""
    ns = np.sort(null)
    n = len(ns)
    hi = np.searchsorted(ns, obs, side="right")
    n_gt = n - hi
    n_eq = hi - np.searchsorted(ns, obs, side="left")
    p = (n_gt + rng.uniform(size=len(obs)) * (n_eq + 1.0)) / (n + 1.0)
    x0 = np.quantile(ns, 1.0 - tail_frac)
    exc = ns[ns > x0] - x0
    lam = float(exc.mean()) if len(exc) else 1.0
    use_tail = n_gt < tail_min
    p_tail = tail_frac * np.exp(-(obs - x0) / max(lam, 1e-12))
    p = np.where(use_tail & (obs > x0), np.minimum(p, p_tail), p)
    p = np.clip(p, 1e-300, 1.0 - 0.5 / (n + 1.0))
    return p, norm.isf(p), use_tail


FIT_STATS = ["pairs", "binned_marg", "binned_nom"]


def _cdf_quantiles(lp: np.ndarray, grid: np.ndarray, qs: tuple[float, ...]) -> np.ndarray:
    """Quantiles of a gridded 1D log density (n_sets, n_grid), via the interpolated trapezoid CDF."""
    p = np.exp(lp - lp.max(axis=1, keepdims=True))
    cdf = np.concatenate([np.zeros((len(p), 1)), np.cumsum(0.5 * (p[:, 1:] + p[:, :-1]), axis=1)], axis=1)
    cdf /= cdf[:, -1:]
    return np.array([[np.interp(q, cdf[i], grid) for q in qs] for i in range(len(p))])


def _hpd(lp: np.ndarray, grid: np.ndarray, truth: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
    """Width and coverage of the gridded HPD set of a 1D log density; truth density is interpolated."""
    p = np.exp(lp - lp.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    order = np.argsort(-p, axis=1)
    ps = np.take_along_axis(p, order, axis=1)
    k = (np.cumsum(ps, axis=1) < level).sum(axis=1)  # cells needed - 1
    thr = ps[np.arange(len(p)), np.minimum(k, p.shape[1] - 1)]
    width = (p >= thr[:, None]).sum(axis=1) * (grid[1] - grid[0])
    p_true = np.array([np.interp(t, grid, p[i]) for i, t in enumerate(truth)])
    return width, (p_true >= thr).astype(np.float64)


def interval_stats(lg: np.ndarray, mu_grid: np.ndarray, kl_grid: np.ndarray, theta: np.ndarray) -> dict[str, np.ndarray]:
    """Limits and intervals from a (n_sets, n_mu, n_kl) log posterior (flat prior on the grid)."""
    lmu = _mu_marginal_logp(lg, kl_grid)
    w = np.ones(len(mu_grid))
    w[0] = w[-1] = 0.5
    lkl = np.log(np.exp(lg - lg.max(axis=(1, 2), keepdims=True)).transpose(0, 2, 1) @ w + 1e-300)
    qmu = _cdf_quantiles(lmu, mu_grid, (0.025, 0.16, 0.5, 0.84, 0.95, 0.975))
    out = {
        "mu95": qmu[:, 4], "mu_lo68": qmu[:, 1], "mu_med": qmu[:, 2], "mu_hi68": qmu[:, 3],
        "mu_cov68": ((theta[:, 0] >= qmu[:, 1]) & (theta[:, 0] <= qmu[:, 3])).astype(np.float64),
        "mu_cov95": ((theta[:, 0] >= qmu[:, 0]) & (theta[:, 0] <= qmu[:, 5])).astype(np.float64),
    }
    i1 = int(np.argmin(np.abs(kl_grid - 1.0)))
    qc = _cdf_quantiles(lg[:, :, i1], mu_grid, (0.16, 0.5, 0.84))
    out["muc_med"], out["muc_w68"] = qc[:, 1], qc[:, 2] - qc[:, 0]
    out["muc_cov68"] = ((theta[:, 0] >= qc[:, 0]) & (theta[:, 0] <= qc[:, 2])).astype(np.float64)
    for lev in (68, 95):
        wd, cv = _hpd(lkl, kl_grid, theta[:, 1], lev / 100)
        out[f"kl_w{lev}"], out[f"kl_cov{lev}"] = wd, cv
    return out


def main() -> None:
    t_start = time.time()
    args = parse_args()
    seed_everything(args.seed)
    device = resolve_device(args.device)
    cfg = PairsConfig.load_json(args.output_dir / "checkpoints" / "config.json")
    cfg.output_dir = args.output_dir
    if args.nuis_config is not None:   # toys/baseline nuisances from another run (e.g. when the PAIRS model was trained with nuisances off)
        cfg.nuisance = PairsConfig.load_json(args.nuis_config).nuisance
    out_dir = args.output_dir / "z0_map"
    out_dir.mkdir(parents=True, exist_ok=True)
    sig = cfg.nuisance.log_sigmas
    print(f"[map] nuisance mode={cfg.nuisance.mode} sigmas={sig}; device={device}", flush=True)
    prior = UniformPrior2D(cfg.prior)
    sc = lambda n: max(int(round(n * args.scale)), 20)  # noqa: E731

    processes = load_or_build_process_cache(cfg.data)
    splits, fstats = build_splits(processes, cfg.data)
    model, _ = load_checkpoint(args.output_dir / "checkpoints" / "stage3_best.pt", cfg, prior, device)
    model.eval()
    emb = _embed_split(model, splits["test"], device=device, batch_size=2048)

    clf, clf_info = get_nominal_scorer(
        args.reference, splits["train_s1"], splits["val"], cfg.model, device, hh_k_factor=cfg.data.hh_k_factor,
        epochs=args.clf_epochs, batches_per_epoch=args.clf_batches, patience=args.clf_patience, seed=args.seed,
    )
    tmpl_stat = ProcessSampler(splits["train_s3"], StatOnlyNuisanceModel(), hh_k_factor=cfg.data.hh_k_factor, feature_stats=fstats)
    nuis_cfg = build_nuisance_model(cfg.nuisance)
    tmpl_marg = ProcessSampler(splits["train_s3"], nuis_cfg, hh_k_factor=cfg.data.hh_k_factor, feature_stats=fstats)
    kw = dict(n_bins=args.n_bins, min_sb_per_bin=args.min_sb_per_bin,
        max_bkg_mc_rel_err=(args.max_bkg_mc_rel_err if args.max_bkg_mc_rel_err > 0 else None), seed=args.seed)
    b_nom = BinnedClassifierNuisanceModel(clf, tmpl_stat, fstats, StatOnlyNuisanceModel(), device, n_nuis_samples=1, **kw)
    b_marg = BinnedClassifierNuisanceModel(clf, tmpl_marg, fstats, nuis_cfg, device, n_nuis_samples=args.n_nuis_samples, **kw)
    logit = {p: clf.score_pool(pool, device).astype(np.float64)
             for p, pool in splits["test"].processes.items()}
    f_yield = {p: b_nom.transform_scores(l) for p, l in logit.items()}
    mu_grid, kl_grid, _ = make_theta_grid(prior, n_mu=args.n_mu_grid, n_kl=args.n_kl_grid)
    base = ProcessSampler(splits["test"], nuis_cfg, hh_k_factor=cfg.data.hh_k_factor)
    print(f"[map] setup done in {time.time() - t_start:.0f}s", flush=True)

    def stats_for(smp: ProcessSampler, theta: np.ndarray, rng: np.random.Generator) -> dict[str, np.ndarray]:
        out: dict[str, list[np.ndarray]] = {k: [] for k in STATS + ["N"]}
        for s in range(0, len(theta), 500):
            th = theta[s : s + 500]
            ds = sample_full_test_sets(smp, prior, fstats, 0, rng, fixed_theta=th)
            n_ev = ds.n_events.astype(np.float64)
            out["N"].append(n_ev)
            out["S_yield"].append(per_set_sums(ds, f_yield))
            cnt = counts_for(ds, f_yield, b_nom.bin_edges)
            grids = {
                key: np.concatenate([bm.log_likelihood_grid(cnt[c : c + args.chunk], mu_grid, kl_grid, include_mc_stat=True)
                                     for c in range(0, len(cnt), args.chunk)])
                for key, bm in (("binned_nom", b_nom), ("binned_marg", b_marg))
            }
            tb = (per_set_sums(ds, emb) / np.maximum(n_ev, 1.0)[:, None]).astype(np.float32)
            grids["pairs"] = _pairs_logpost_grid(model, tb, ds.n_events, mu_grid, kl_grid, device)
            for key, lg in grids.items():
                out[key].append(compute_mu_upper_limits_and_q0(_mu_marginal_logp(lg, kl_grid), mu_grid)[1])
                for k2, v in interval_stats(lg, mu_grid, kl_grid, th).items():
                    out.setdefault(f"{key}:{k2}", []).append(v)
        return {k: np.concatenate(v) for k, v in out.items()}

    def run(label: str, smp: ProcessSampler, theta: np.ndarray, rng: np.random.Generator) -> dict[str, np.ndarray]:
        t1 = time.time()
        r = stats_for(smp, theta, rng)
        print(f"[map]   {label}: {len(theta)} sets, <N>={r['N'].mean():.0f}, {time.time() - t1:.0f}s", flush=True)
        return r

    def theta_null(n: int, rng: np.random.Generator) -> np.ndarray:
        return np.stack([np.zeros(n), rng.uniform(prior.low[1], prior.high[1], size=n)], axis=-1)

    def psi_of(shifts: dict[str, float]) -> dict[str, float]:
        return {p: float(np.exp(sig.get(p, 0.0) * z)) for p, z in shifts.items()}

    raw: dict[str, dict[str, np.ndarray]] = {}
    rng = np.random.default_rng(args.seed)

    def save() -> None:
        np.savez_compressed(out_dir / "stats.npz", **{f"{k}/{s}": v for k, d in raw.items() for s, v in d.items()})

    # --- nulls -------------------------------------------------------------------------------------------
    nominal = with_psi(base, {})
    raw["null/nominal"] = run("null nominal", nominal, theta_null(sc(args.n_null_nominal), rng), rng)
    n_pp, n_draw = sc(args.n_null_priorpred), max(int(args.n_priorpred_draws * min(args.scale, 1.0)), 5)
    parts = []
    t1 = time.time()
    for g, n_g in enumerate(np.diff(np.linspace(0, n_pp, n_draw + 1).astype(int))):
        z = {p: float(rng.normal()) for p, s in sig.items() if s > 0}
        parts.append(stats_for(with_psi(base, psi_of(z)), theta_null(int(n_g), rng), rng))
    raw["null/priorpred"] = {k: np.concatenate([p_[k] for p_ in parts]) for k in parts[0]}
    print(f"[map]   null prior-predictive: {n_pp} sets over {n_draw} nuisance draws, {time.time() - t1:.0f}s", flush=True)
    save()

    # --- signal scans at nominal nuisances -----------------------------------------------------------------
    scan_pts = sorted({(m, 1.0) for m in MU_SCAN} | {(1.0, k) for k in KL_SCAN})
    for mu, kl in scan_pts:
        raw[f"sig/mu={mu:g},kl={kl:g}"] = run(f"signal mu={mu:g} kl={kl:g}", nominal, np.tile([mu, kl], (sc(args.n_sig_scan), 1)), rng)
    save()

    # --- SM at shifted nuisance points ----------------------------------------------------------------------
    for name, shifts in NUIS_POINTS.items():
        if name == "nominal":
            continue
        smp = with_psi(base, psi_of(shifts))
        raw[f"null/{name}"] = run(f"null {name}", smp, theta_null(sc(args.n_null_shift), rng), rng)
        raw[f"sm/{name}"] = run(f"SM {name}", smp, np.tile([1.0, 1.0], (sc(args.n_sig_nuis), 1)), rng)
        save()
    raw["sm/nominal"] = raw["sig/mu=1,kl=1"]

    # --- calibration ------------------------------------------------------------------------------------------
    rcal = np.random.default_rng(args.seed + 7)

    def zsum(obs: np.ndarray, null: np.ndarray) -> dict:
        _, z, tail = z_tail(obs, null, rcal, args.tail_min, args.tail_frac)
        q = np.quantile(z, [0.16, 0.5, 0.84])
        return {"median": float(q[1]), "q16": float(q[0]), "q84": float(q[2]), "tail_frac_used": float(tail.mean())}

    summary: dict = {"signal_scan": {}, "nuisance": {}}
    for mu, kl in scan_pts:
        key = f"mu={mu:g},kl={kl:g}"
        summary["signal_scan"][key] = {
            st: {cal: zsum(raw[f"sig/{key}"][st], raw[f"null/{cal}"][st]) for cal in ("nominal", "priorpred")} for st in STATS
        }
    alpha2 = float(norm.sf(2.0))
    for name in NUIS_POINTS:
        rec = {}
        for st in STATS:
            sm, null_here = raw[f"sm/{name}"][st], raw[f"null/{name}"][st]
            r = {cal: zsum(sm, raw[f"null/{c}"][st]) for cal, c in (("naive", "nominal"), ("priorpred", "priorpred"))}
            r["oracle"] = zsum(sm, null_here)
            for cal, c in (("naive", "nominal"), ("priorpred", "priorpred")):
                p_fp, _, _ = z_tail(null_here, raw[f"null/{c}"][st], rcal, args.tail_min, args.tail_frac)
                r[f"fp_Z2_{cal}"] = float(np.mean(p_fp <= alpha2))
            rec[st] = r
        summary["nuisance"][name] = rec

    def iv(r: dict[str, np.ndarray], st: str) -> dict:
        g = lambda k: r[f"{st}:{k}"]  # noqa: E731
        return {
            "mu_med": float(np.median(g("mu_med"))), "mu_w68": float(np.median(g("mu_hi68") - g("mu_lo68"))),
            "mu_cov68": float(g("mu_cov68").mean()), "mu_cov95": float(g("mu_cov95").mean()),
            "muc_med": float(np.median(g("muc_med"))), "muc_w68": float(np.median(g("muc_w68"))),
            "muc_cov68": float(g("muc_cov68").mean()),
            "kl_w68": float(np.median(g("kl_w68"))), "kl_cov68": float(g("kl_cov68").mean()),
            "kl_w95": float(np.median(g("kl_w95"))), "kl_cov95": float(g("kl_cov95").mean()),
        }

    summary["intervals"] = {f"sig/mu={m:g},kl={k:g}": {st: iv(raw[f"sig/mu={m:g},kl={k:g}"], st) for st in FIT_STATS}
                            for m, k in scan_pts}
    summary["intervals"].update({f"sm/{n}": {st: iv(raw[f"sm/{n}"], st) for st in FIT_STATS} for n in NUIS_POINTS if n != "nominal"})
    summary["mu95_null"] = {
        k[5:]: {st: [float(np.quantile(d[f"{st}:mu95"], q)) for q in (0.16, 0.5, 0.84)] for st in FIT_STATS}
        for k, d in raw.items() if k.startswith("null/")
    }

    meta = {
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "classifier": clf_info, "log_sigmas": sig, "nuis_points": NUIS_POINTS, "mu_scan": MU_SCAN, "kl_scan": KL_SCAN,
        "mean_N": {k: float(d["N"].mean()) for k, d in raw.items()},
        "runtime_s": time.time() - t_start,
    }
    (out_dir / "z0_map.json").write_text(json.dumps({"_meta": meta, "summary": summary}, indent=2))

    # --- printout ---------------------------------------------------------------------------------------------
    def f(r: dict) -> str:
        return f"{r['median']:5.2f} [{r['q16']:5.2f},{r['q84']:5.2f}]" + ("*" if r["tail_frac_used"] > 0.5 else " ")

    for cal in ("nominal", "priorpred"):
        print(f"\n=== signal scan at nominal nuisances: median Z0 [16,84], {cal} null  (* = median from tail fit) ===")
        print(f"{'point':<16}" + "".join(f"{s:>22}" for s in STATS))
        for mu, kl in scan_pts:
            key = f"mu={mu:g},kl={kl:g}"
            print(f"{key:<16}" + "".join(f"{f(summary['signal_scan'][key][s][cal]):>22}" for s in STATS))
    for cal in ("naive", "priorpred", "oracle"):
        print(f"\n=== SM at shifted nuisances: median Z0 [16,84], {cal} calibration ===")
        print(f"{'point':<16}" + "".join(f"{s:>22}" for s in STATS))
        for name in NUIS_POINTS:
            print(f"{name:<16}" + "".join(f"{f(summary['nuisance'][name][s][cal]):>22}" for s in STATS))
    for cal in ("naive", "priorpred"):
        print(f"\n=== false-positive rate P(Z>2) of mu=0 sets, {cal} calibration (nominal 2.3%) ===")
        print(f"{'point':<16}" + "".join(f"{s:>22}" for s in STATS))
        for name in NUIS_POINTS:
            print(f"{name:<16}" + "".join(f"{100 * summary['nuisance'][name][s][f'fp_Z2_{cal}']:>21.1f}%" for s in STATS))

    print("\n=== expected 95% upper limit on mu from mu=0 sets: median [16,84] ===")
    print(f"{'null':<16}" + "".join(f"{s:>22}" for s in FIT_STATS))
    for k, d in summary["mu95_null"].items():
        print(f"{k:<16}" + "".join(f"{d[s][1]:>9.2f} [{d[s][0]:.2f},{d[s][2]:.2f}]" for s in FIT_STATS))
    print("\n=== intervals: mu median / 68% width / cov68 / cov95  |  mu given kl=1: median / 68% width / cov68 (meaningful at kl=1)  |   kl 68% HPD width / cov68 / cov95 ===")
    for k, d in summary["intervals"].items():
        for s in FIT_STATS:
            r = d[s]
            print(f"{k:<22}{s:<12} mu {r['mu_med']:5.2f} {r['mu_w68']:5.2f} {r['mu_cov68']:5.2f} {r['mu_cov95']:5.2f}"
                  f"  | mu|kl=1 {r['muc_med']:5.2f} {r['muc_w68']:5.2f} {r['muc_cov68']:5.2f}"
                  f"   | kl {r['kl_w68']:5.2f} {r['kl_cov68']:5.2f} {r['kl_cov95']:5.2f}")

    # --- plot -----------------------------------------------------------------------------------------------------
    cmap = plt.get_cmap("tab10")
    fig, axes = plt.subplots(1, 4, figsize=(22, 5))
    for ax, (xs, keyf, xlabel) in zip(
        axes[:2],
        ((MU_SCAN, lambda v: f"mu={v:g},kl=1", "true mu (kl = 1)"), (KL_SCAN, lambda v: f"mu=1,kl={v:g}", "true kl (mu = 1)")),
    ):
        for k, st in enumerate(STATS):
            for cal, ls in (("nominal", "-"), ("priorpred", ":")):
                med = [summary["signal_scan"][keyf(v)][st][cal]["median"] for v in xs]
                ax.plot(xs, med, "o" + ls, color=cmap(k), ms=4, label=f"{st} ({cal} null)" if ax is axes[0] else None)
        ax.set(xlabel=xlabel, ylabel="median calibrated Z0", title=f"Z0 vs {xlabel}")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    names = list(NUIS_POINTS)
    x = np.arange(len(names))
    for k, st in enumerate(STATS):
        for cal, ls in (("naive", "-"), ("priorpred", ":"), ("oracle", "--")):
            axes[2].plot(x, [summary["nuisance"][n][st][cal]["median"] for n in names], "o" + ls, color=cmap(k), ms=4,
                         label=f"{st} ({cal})")
        axes[3].plot(x, [100 * summary["nuisance"][n][st]["fp_Z2_naive"] for n in names], "o-", color=cmap(k), label=f"{st} naive")
        axes[3].plot(x, [100 * summary["nuisance"][n][st]["fp_Z2_priorpred"] for n in names], "o:", color=cmap(k), label=f"{st} prior-pred")
    axes[2].set(ylabel="median calibrated Z0 at SM", title="SM, shifted nuisances")
    axes[2].legend(fontsize=6)
    axes[3].axhline(100 * alpha2, color="k", ls="--", lw=0.8)
    axes[3].set_yscale("log")
    axes[3].set(ylabel="% of mu=0 sets with Z>2", title="False-positive rate")
    axes[3].legend(fontsize=6)
    for ax in axes[2:]:
        ax.set_xticks(x, names, rotation=30, ha="right")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "z0_map.png", dpi=140)
    plt.close(fig)
    print(f"\n[map] saved {out_dir}/; total runtime {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
