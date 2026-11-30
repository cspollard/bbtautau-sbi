"""Empirically calibrated discovery significance Z0 of several test statistics under nuisance shifts.

Purpose
-------
Compare, on identical pseudo-datasets drawn from the *test* split, the power (calibrated Z0 on
SM sets, mu=1, kl=1) and the robustness (false-positive rate on mu=0 sets) of six statistics,
at the nominal nuisance point and at a handful of shifted rate-nuisance points:

  probe         Linear probe of the PAIRS mean embedding: S_raw ~ w . [N*Tbar, N, 1], fitted on
                pseudo-datasets from the disjoint ``train_s3`` split at the nominal nuisance point.
  S_raw         Unbinned classifier sum  S = sum_i ln(1 + p_s/p_b)(x_i)  (logit = ln p_s/p_b).
  S_yield       Same but with the s_tot/b_tot yield factor: sum_i ln(1 + (s/b) p_s/p_b)(x_i), i.e.
                the per-event score used for the binned fit.
  binned_nom    Binned ln(1+s/b) likelihood fit, templates at the nominal nuisance point (q0).
  binned_marg   Same, templates marginalised over the saved nuisance model (prior draws; q0).
  pairs         Full PAIRS Stage 3 posterior, q0 from the kl-marginalised mu posterior.

All statistics are oriented "larger = more signal-like". Z0 = Phi^-1(1 - p) with an empirical,
tie-randomised p-value  p = (#{null > obs} + U (#{null == obs} + 1)) / (N_null + 1)  (floored at
0.5/(N_null+1)); ties matter for q0 statistics, which are exactly 0 for many sets.

Two calibrations per nuisance point:
  naive   null (mu=0) sets drawn at the NOMINAL nuisance point (what a naive analyst would do);
  oracle  null (mu=0) sets drawn at the SAME shifted nuisance point (pure power).
False-positive rate: fraction of mu=0 sets at the shifted point whose naive p-value is below
the Z=2 / Z=3 one-sided thresholds (nominal: 2.3% / 0.135%).

Nuisance shifts: rate nuisances are log-normal, psi_p = exp(sigma_p z_p) with sigma_p from the
saved config. A point fixes z (in sigma units); the sets are drawn with the process yields
multiplied by psi_p (Poisson counts and thus N shift; event kinematics unchanged). The model was
trained with the ``norm`` mode only, so shape nuisances are not considered.

Inputs (all from --output-dir, default the production run)
  checkpoints/config.json, checkpoints/stage3_best.pt   (PAIRS is NOT retrained here)
  plus the MC cache referenced by the config. The nominal classifier and the probe are trained here
  (classifier on train_s1 + val, as in run_binned_classifier.py; probe on train_s3).
  --reference PATH loads a pretrained ReferenceRatioEnsemble (kl=1 scorer) instead of training the
  classifier; recorded as _meta.classifier.

Outputs (<output-dir>/z0_comparison/)
  z0_comparison.json   summary tables, counts, runtime, probe/classifier diagnostics
  stats.npz            raw per-set statistics for every point/ensemble (for re-analysis)
  z0_vs_nuisance.png   median Z0 [16,84]% per statistic vs nuisance point (naive, oracle) + FP rate

Example
  cd inference && uv run python run_z0_comparison.py --device mps \\
      --output-dir outputs/norm_k3_l256_mu150_clf_is_n2_95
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
    SampledEventDatasetBatch,
    make_theta_grid,
    sample_full_test_sets,
    get_nominal_scorer,
)
from pairs_bbtautau.config import DEFAULT_INFERENCE_DIR, PairsConfig, resolve_device, seed_everything
from pairs_bbtautau.data import build_splits, load_or_build_process_cache
from pairs_bbtautau.metrics import compute_mu_upper_limits_and_q0
from pairs_bbtautau.physics import ProcessSampler, StatOnlyNuisanceModel, UniformPrior2D, build_nuisance_model
from pairs_bbtautau.stages import _embed_split, load_checkpoint
from run_binned_classifier import _binned_loglik_grid, _mu_marginal_logp, _pairs_logpost_grid

STATS = ["probe", "S_raw", "S_yield", "binned_nom", "binned_marg", "pairs"]
# nuisance point name -> {process: shift in sigma units}
DEFAULT_POINTS: dict[str, dict[str, float]] = {
    "nominal": {},
    "top+1s": {"top": 1.0},
    "top-1s": {"top": -1.0},
    "DYbb+1s": {"DYbb": 1.0},
    "DYbb-1s": {"DYbb": -1.0},
    "top+1s,DYbb-1s": {"top": 1.0, "DYbb": -1.0},
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Calibrated Z0 of probe / unbinned S / binned fit / PAIRS under nuisance shifts.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--output-dir", type=Path, default=DEFAULT_INFERENCE_DIR / "outputs" / "norm_k3_l256_mu150_clf_is_n2_95",
                   help="PAIRS run dir (checkpoints/config.json + stage3_best.pt). Results go to <dir>/z0_comparison/.")
    p.add_argument("--n-null-nominal", type=int, default=4000, help="mu=0 sets at the nominal point.")
    p.add_argument("--n-null-shift", type=int, default=2000, help="mu=0 sets at each shifted point (oracle calibration).")
    p.add_argument("--n-sm", type=int, default=1000, help="SM (mu=1,kl=1) sets per nuisance point.")
    p.add_argument("--n-probe-train", type=int, default=4000, help="Probe training sets (train_s3, nominal, theta~prior).")
    p.add_argument("--probe-ridge", type=float, default=1e-3, help="Relative ridge strength for the probe fit.")
    p.add_argument("--points", nargs="*", default=None,
                   help=f"Subset of nuisance points to run (default all): {list(DEFAULT_POINTS)}")
    p.add_argument("--n-bins", type=int, default=25)
    p.add_argument("--min-sb-per-bin", type=float, default=0.5)
    p.add_argument("--max-bkg-mc-rel-err", type=float, default=0.2,
                   help="Merge bins until the background template's relative MC stat error sqrt(sum w^2)/sum w is at most this (<= 0 disables).")
    p.add_argument("--n-nuis-samples", type=int, default=32, help="Prior nuisance draws for binned_marg templates.")
    p.add_argument("--no-mc-stat", action="store_true", help="Plain Poisson instead of Gamma-Poisson MC-stat likelihood.")
    p.add_argument("--clf-epochs", type=int, default=30)
    p.add_argument("--clf-batches", type=int, default=150)
    p.add_argument("--clf-patience", type=int, default=10)
    p.add_argument("--n-mu-grid", type=int, default=41)
    p.add_argument("--n-kl-grid", type=int, default=31)
    p.add_argument("--chunk", type=int, default=10, help="Sets per binned-likelihood chunk (memory knob).")
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--reference", type=Path, default=None,
                   help="Pretrained ReferenceRatioEnsemble file (pairs_bbtautau/reference_ratio.py); if given, use its kl=1 scorer instead of training the legacy NominalClassifier.")
    p.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    return p.parse_args()


def shifted_sampler(split, cfg: PairsConfig, shifts: dict[str, float]) -> tuple[ProcessSampler, dict[str, float]]:
    """ProcessSampler whose Poisson yields are scaled by psi_p = exp(sigma_p * z_p).

    ``sample_full_test_sets`` reads ``bkg_yields`` and calls ``hh_expected_yield(mu, kl, None)``, so the
    per-process multipliers are baked into those two members of a shallow copy.
    """
    nuis = build_nuisance_model(cfg.nuisance) if cfg.nuisance.mode != "stat_only" else StatOnlyNuisanceModel()
    psi = {p: float(np.exp(cfg.nuisance.log_sigmas.get(p, 0.0) * z)) for p, z in shifts.items()}
    base = ProcessSampler(split, nuis, hh_k_factor=cfg.data.hh_k_factor)
    smp = copy.copy(base)
    smp.bkg_yields = {b: y * psi.get(b, 1.0) for b, y in base.bkg_yields.items()}
    orig = base.hh_expected_yield
    smp.hh_expected_yield = lambda mu, kl, _psi=None: orig(mu, kl, psi)  # type: ignore[method-assign]
    return smp, psi


def per_set_sums(ds: SampledEventDatasetBatch, event_arrays: dict[str, np.ndarray]) -> np.ndarray:
    """Sum of a per-event array over each set's events (event_arrays: process -> (n_events_pool, ...))."""
    first = next(iter(event_arrays.values()))
    out = np.zeros((len(ds.theta),) + first.shape[1:], dtype=np.float64)
    for j, m in enumerate(ds.proc_indices):
        for p, idx in m.items():
            if len(idx):
                out[j] += event_arrays[p][idx].sum(axis=0, dtype=np.float64)
    return out


def counts_for(ds: SampledEventDatasetBatch, scores: dict[str, np.ndarray], edges: np.ndarray) -> np.ndarray:
    counts = np.zeros((len(ds.theta), len(edges) - 1))
    for j, m in enumerate(ds.proc_indices):
        sc = [scores[p][idx] for p, idx in m.items() if len(idx)]
        if sc:
            counts[j] = np.histogram(np.concatenate(sc), bins=edges)[0]
    return counts


def empirical_z(obs: np.ndarray, null: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tie-randomised empirical one-sided p-value -> (p, z, tie_mask)."""
    ns = np.sort(null)
    n = len(ns)
    n_gt = n - np.searchsorted(ns, obs, side="right")
    n_eq = np.searchsorted(ns, obs, side="right") - np.searchsorted(ns, obs, side="left")
    p = (n_gt + rng.uniform(size=len(obs)) * (n_eq + 1.0)) / (n + 1.0)
    p = np.clip(p, 0.5 / (n + 1.0), 1.0 - 0.5 / (n + 1.0))
    return p, norm.isf(p), n_eq > 0


def quant(a: np.ndarray) -> list[float]:
    return [float(np.quantile(a, v)) for v in (0.16, 0.5, 0.84)]


def main() -> None:
    t_start = time.time()
    args = parse_args()
    seed_everything(args.seed)
    device = resolve_device(args.device)
    cfg = PairsConfig.load_json(args.output_dir / "checkpoints" / "config.json")
    cfg.output_dir = args.output_dir
    out_dir = args.output_dir / "z0_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    points = {k: v for k, v in DEFAULT_POINTS.items() if args.points is None or k in args.points or k == "nominal"}
    print(f"[z0] nuisance mode={cfg.nuisance.mode} sigmas={cfg.nuisance.log_sigmas}; k={cfg.data.hh_k_factor}; device={device}")
    if cfg.nuisance.mode == "stat_only":
        print("[z0][WARNING] model trained stat_only; shifted points are out-of-distribution for PAIRS.")
    prior = UniformPrior2D(cfg.prior)
    mc_stat = not args.no_mc_stat

    processes = load_or_build_process_cache(cfg.data)
    splits, fstats = build_splits(processes, cfg.data)
    model, _ = load_checkpoint(args.output_dir / "checkpoints" / "stage3_best.pt", cfg, prior, device)
    model.eval()
    emb = {name: _embed_split(model, splits[name], device=device, batch_size=2048) for name in ("test", "train_s3")}

    # ---- classifier + binned models ---------------------------------------------------------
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
    print(f"[z0] binned: {b_nom.n_bins} bins; marginalised templates over {args.n_nuis_samples} prior draws")

    logit = {
        name: {
            p: clf.score_pool(pool, device).astype(np.float64)
            for p, pool in splits[name].processes.items()
        }
        for name in ("test", "train_s3")
    }
    f_raw = {n: {p: np.log1p(np.exp(np.clip(l, -30, 30))) for p, l in d.items()} for n, d in logit.items()}
    f_yield = {n: {p: b_nom.transform_scores(l) for p, l in d.items()} for n, d in logit.items()}
    mu_grid, kl_grid, _ = make_theta_grid(prior, n_mu=args.n_mu_grid, n_kl=args.n_kl_grid)

    # ---- probe: fit S_raw ~ [N*Tbar, N, 1] on train_s3 sets (disjoint from evaluation) ---------------
    rng_probe = np.random.default_rng(args.seed + 1)
    smp_tr, _ = shifted_sampler(splits["train_s3"], cfg, {})
    ds_tr = sample_full_test_sets(smp_tr, prior, fstats, args.n_probe_train, rng_probe)

    def probe_features(ds: SampledEventDatasetBatch, split_name: str) -> np.ndarray:
        sum_t = per_set_sums(ds, emb[split_name])
        return np.concatenate([sum_t, ds.n_events[:, None].astype(np.float64)], axis=1)

    x_tr = probe_features(ds_tr, "train_s3")
    y_tr = per_set_sums(ds_tr, f_raw["train_s3"])
    n_fit = int(0.8 * len(y_tr))
    mean, std = x_tr[:n_fit].mean(0), x_tr[:n_fit].std(0) + 1e-12

    def fit(xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, float]:
        z = (xs - mean) / std
        z1 = np.concatenate([z, np.ones((len(z), 1))], axis=1)
        ym = ys.mean()
        a = z1.T @ z1 + args.probe_ridge * len(z) * np.eye(z1.shape[1])
        return np.linalg.solve(a, z1.T @ (ys - ym)), float(ym)

    def apply(w: np.ndarray, ym: float, xs: np.ndarray) -> np.ndarray:
        z = (xs - mean) / std
        return np.concatenate([z, np.ones((len(z), 1))], axis=1) @ w + ym

    w_probe, y_mean = fit(x_tr[:n_fit], y_tr[:n_fit])
    r_held = float(np.corrcoef(apply(w_probe, y_mean, x_tr[n_fit:]), y_tr[n_fit:])[0, 1])
    print(f"[z0] probe fitted on {n_fit} sets; held-out Pearson r with S_raw = {r_held:.4f}")
    w_probe, y_mean = fit(x_tr, y_tr)  # refit on all training sets

    # ---- per-ensemble statistics --------------------------------------------------------------------
    def compute_stats(smp: ProcessSampler, theta: np.ndarray, rng: np.random.Generator, label: str) -> dict[str, np.ndarray]:
        t1 = time.time()
        out: dict[str, list[np.ndarray]] = {k: [] for k in STATS + ["N", "q0_binned_nom", "q0_binned_marg", "q0_pairs"]}
        step = 500
        for s in range(0, len(theta), step):
            ds = sample_full_test_sets(smp, prior, fstats, 0, rng, fixed_theta=theta[s : s + step])
            n_ev = ds.n_events.astype(np.float64)
            out["N"].append(n_ev)
            out["S_raw"].append(per_set_sums(ds, f_raw["test"]))
            out["S_yield"].append(per_set_sums(ds, f_yield["test"]))
            out["probe"].append(apply(w_probe, y_mean, probe_features(ds, "test")))
            cnt = counts_for(ds, f_yield["test"], b_nom.bin_edges)
            for key, bm in (("binned_nom", b_nom), ("binned_marg", b_marg)):
                parts = []
                for c in range(0, len(cnt), args.chunk):
                    ll = bm.log_likelihood_grid(cnt[c : c + args.chunk], mu_grid, kl_grid, include_mc_stat=mc_stat)
                    parts.append(_mu_marginal_logp(ll, kl_grid))
                q0 = compute_mu_upper_limits_and_q0(np.concatenate(parts), mu_grid)[1]
                out[key].append(q0)
                out["q0_" + key].append(q0)
            tb = (per_set_sums(ds, emb["test"]) / np.maximum(n_ev, 1.0)[:, None]).astype(np.float32)
            lp = _pairs_logpost_grid(model, tb, ds.n_events, mu_grid, kl_grid, device)
            q0 = compute_mu_upper_limits_and_q0(_mu_marginal_logp(lp, kl_grid), mu_grid)[1]
            out["pairs"].append(q0)
            out["q0_pairs"].append(q0)
        res = {k: np.concatenate(v) for k, v in out.items()}
        print(f"[z0]   {label}: {len(theta)} sets in {time.time() - t1:.0f}s", flush=True)
        return res

    def theta_null(n: int, rng: np.random.Generator) -> np.ndarray:
        return np.stack([np.zeros(n), rng.uniform(prior.low[1], prior.high[1], size=n)], axis=-1)

    raw: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for i, (pname, shifts) in enumerate(points.items()):
        rng = np.random.default_rng(args.seed + 1000 + i)
        smp, psi = shifted_sampler(splits["test"], cfg, shifts)
        print(f"[z0] point {pname!r}: psi={psi}", flush=True)
        n_null = args.n_null_nominal if pname == "nominal" else args.n_null_shift
        raw[pname] = {
            "null": compute_stats(smp, theta_null(n_null, rng), rng, "null (mu=0)"),
            "sm": compute_stats(smp, np.tile([1.0, 1.0], (args.n_sm, 1)), rng, "SM (mu=1,kl=1)"),
        }
        np.savez_compressed(
            out_dir / "stats.npz",
            **{f"{pn}/{ens}/{k}": v for pn, d in raw.items() for ens, dd in d.items() for k, v in dd.items()},
        )

    # ---- calibration ----------------------------------------------------------------------------------
    rng_cal = np.random.default_rng(args.seed + 99)
    alpha = {"Z2": float(norm.sf(2.0)), "Z3": float(norm.sf(3.0))}
    summary: dict[str, dict] = {}
    for pname in points:
        summary[pname] = {}
        for st in STATS:
            sm = raw[pname]["sm"][st]
            rec: dict = {}
            for cal, null in (("naive", raw["nominal"]["null"][st]), ("oracle", raw[pname]["null"][st])):
                _, z, tie = empirical_z(sm, null, rng_cal)
                q = quant(z)
                rec[cal] = {"median": q[1], "q16": q[0], "q84": q[2], "tie_frac_sm": float(tie.mean())}
            p_fp, _, _ = empirical_z(raw[pname]["null"][st], raw["nominal"]["null"][st], rng_cal)
            n_fp = len(p_fp)
            rec["fp_rate_naive"] = {k: float(np.mean(p_fp <= a)) for k, a in alpha.items()}
            rec["fp_rate_naive_expected"] = alpha
            rec["fp_n_sets"] = int(n_fp)
            if st in ("binned_nom", "binned_marg", "pairs"):
                rec["q0_null_frac_zero"] = float(np.mean(raw[pname]["null"][st] <= 0.0))
                rec["q0_sm_frac_zero"] = float(np.mean(sm <= 0.0))
                rec["q0_null_quantiles_16_50_84_99"] = [float(np.quantile(raw[pname]["null"][st], v)) for v in (0.16, 0.5, 0.84, 0.99)]
                rec["q0_sm_quantiles_16_50_84"] = quant(sm)
            summary[pname][st] = rec

    runtime = time.time() - t_start
    meta = {
        "command_args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "classifier": clf_info, "nuisance_mode": cfg.nuisance.mode, "log_sigmas": cfg.nuisance.log_sigmas,
        "points": points,
        "counts": {"null_nominal": args.n_null_nominal, "null_per_shifted_point": args.n_null_shift,
                   "sm_per_point": args.n_sm, "probe_train_sets": args.n_probe_train},
        "probe_heldout_pearson_r_with_S_raw": r_held,
        "binned": {"n_bins": b_nom.n_bins, "n_nuis_draws_marg": args.n_nuis_samples, "mc_stat": mc_stat,
                   "grid": [args.n_mu_grid, args.n_kl_grid]},
        "mean_N": {pn: float(raw[pn]["null"]["N"].mean()) for pn in points},
        "runtime_s": runtime,
    }
    (out_dir / "z0_comparison.json").write_text(json.dumps({"_meta": meta, "summary": summary}, indent=2))

    # ---- printout -----------------------------------------------------------------------------------------
    def fmt(r: dict) -> str:
        return f"{r['median']:.2f} [{r['q16']:.2f},{r['q84']:.2f}]"

    for cal in ("naive", "oracle"):
        print(f"\n=== median calibrated Z0 on SM sets [16%,84%], {cal} calibration ===")
        print(f"{'point':<16}" + "".join(f"{s:>22}" for s in STATS))
        for pn in points:
            print(f"{pn:<16}" + "".join(f"{fmt(summary[pn][s][cal]):>22}" for s in STATS))
    print("\n=== false-positive rate of mu=0 sets under naive calibration: P(Z>2) / P(Z>3) (nominal: 2.3% / 0.135%) ===")
    print(f"{'point':<16}" + "".join(f"{s:>22}" for s in STATS))
    for pn in points:
        print(f"{pn:<16}" + "".join(
            f"{100 * summary[pn][s]['fp_rate_naive']['Z2']:>14.1f}% /{100 * summary[pn][s]['fp_rate_naive']['Z3']:>5.1f}%" for s in STATS))

    # ---- plot ----------------------------------------------------------------------------------------------------
    names = list(points)
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    cmap = plt.get_cmap("tab10")
    for ax, cal in zip(axes[:2], ("naive", "oracle")):
        for k, st in enumerate(STATS):
            med = np.array([summary[n][st][cal]["median"] for n in names])
            lo = np.array([summary[n][st][cal]["q16"] for n in names])
            hi = np.array([summary[n][st][cal]["q84"] for n in names])
            ax.errorbar(x + (k - len(STATS) / 2) * 0.1, med, yerr=[med - lo, hi - med], fmt="o-", ms=4, lw=1,
                        capsize=2, color=cmap(k), label=st)
        ax.set_xticks(x, names, rotation=30, ha="right")
        ax.set(ylabel="Calibrated Z0 on SM sets (median, 16-84%)",
               title=f"{cal} calibration" + (" (null at nominal)" if cal == "naive" else " (null at same point)"))
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    for k, st in enumerate(STATS):
        axes[2].plot(x, [100 * summary[n][st]["fp_rate_naive"]["Z2"] for n in names], "o-", color=cmap(k), label=st)
    axes[2].axhline(100 * alpha["Z2"], color="k", ls="--", lw=0.8)
    axes[2].set_yscale("log")
    axes[2].set_xticks(x, names, rotation=30, ha="right")
    axes[2].set(ylabel="% of mu=0 sets with naive Z>2", title="False-positive rate (dashed: nominal 2.3%)")
    axes[2].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "z0_vs_nuisance.png", dpi=150)
    plt.close(fig)
    print(f"\n[z0] saved {out_dir}/ (json, stats.npz, png); total runtime {runtime / 60:.1f} min")


if __name__ == "__main__":
    main()
