"""Asimov forecast of the nuisance-PROFILED binned fit's kl interval at mu = 1 (best case for the binned baseline).

Same classifier, ln(1 + (S/B) p_s/p_b) binning (8 effective bins) and nominal templates as the `binned_marg` baseline,
but the per-process log-normal rate nuisances (top, DYbb, ZH, higgs, HH; sigma from the config) are profiled
(L-BFGS) instead of marginalised over prior draws. Asimov data: expected counts at (mu = 1, true kl) with the true
rate multipliers for the mode ("nominal", "ttbar+30%", "DY+30%"); the Gaussian constraints are centred on the true
nuisance values, so the Asimov minimum is at the truth (slightly optimistic compared with a constraint centred
at nominal). Interval: {kl : q(kl) <= 1}, q = 2 (NLL_profiled - NLL_min), the asymptotic 68% set (3.84 for 95%).
MC template statistics are ignored. Variants: "profiled" and "stat_only" (nuisances fixed at truth). True kl:
-3, -2, -1, 0, 1, 2, 3 on a 61-point kl grid in [-5, 10].
Not directly comparable with the toy-based belts: the Asimov set is the Delta-chi2 interval, the belts are
Neyman sets with median lengths over finite-statistics toys (expect differences of ~10-15%).

Requires (inputs):
  <output-dir>/checkpoints/config.json and stage3_best.pt  (the trained PAIRS run; written by run_pipeline.py; the
      results in findings/2026-12-09-kl-belt-intervals.md use outputs/mu15_lr3) and the cached MC processes of its data config.
  The legacy NominalClassifier (the "nominal-only classifier": SM-trained score) is trained in-process, ~60 s,
  seed 321 (--seed); it is not saved, so reruns retrain it (MPS training need not be bit-for-bit reproducible).

Outputs (<output-dir>/kl_profiled_forecast/):
  forecast.json   per (mode, true kl): len68 / len95 for profiled and stat_only; means per mode
Runtime ~1.5 min on MPS (classifier ~60 s; measured: 77 s).

Example: cd inference && uv run python run_kl_profiled_forecast.py --device mps --output-dir outputs/mu15_lr3
Finding: findings/2026-12-09-kl-belt-intervals.md (profiled forecast: ~4.1 at all three modes, stat-only ~3.5)
"""
from __future__ import annotations

import argparse, json, time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from pairs_bbtautau.benchmarks import BinnedClassifierNuisanceModel, make_theta_grid, get_nominal_scorer
from pairs_bbtautau.config import PairsConfig, resolve_device, seed_everything
from pairs_bbtautau.data import build_splits, load_or_build_process_cache
from pairs_bbtautau.physics import ProcessSampler, StatOnlyNuisanceModel, UniformPrior2D, hh_reweight_coefficients

KL_TRUE = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
MODES = {"nominal": {}, "ttbar+30%": {"top": 1.3}, "DY+30%": {"DYbb": 1.3}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, default=Path("outputs/mu15_lr3"))
    ap.add_argument("--seed", type=int, default=321)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    t0 = time.time()
    seed_everything(a.seed)
    device = resolve_device(a.device)
    cfg = PairsConfig.load_json(a.output_dir / "checkpoints" / "config.json")
    out = a.output_dir / "kl_profiled_forecast"
    out.mkdir(exist_ok=True)
    sig = cfg.nuisance.log_sigmas
    prior = UniformPrior2D(cfg.prior)
    splits, fstats = build_splits(load_or_build_process_cache(cfg.data), cfg.data)
    clf, _ = get_nominal_scorer(None, splits["train_s1"], splits["val"], cfg.model, device, hh_k_factor=cfg.data.hh_k_factor,
                                epochs=30, batches_per_epoch=150, patience=10, seed=a.seed)
    tmpl = ProcessSampler(splits["train_s3"], StatOnlyNuisanceModel(), hh_k_factor=cfg.data.hh_k_factor, feature_stats=fstats)
    b_nom = BinnedClassifierNuisanceModel(clf, tmpl, fstats, StatOnlyNuisanceModel(), device, n_nuis_samples=1,
                                          n_bins=25, min_sb_per_bin=0.5, max_bkg_mc_rel_err=0.2, seed=a.seed)
    edges = b_nom.bin_edges
    procs = list(tmpl.backgrounds)
    T = {p: np.histogram(b_nom.transform_scores(clf.score_pool(splits["train_s3"].processes[p], device)), bins=edges,
                         weights=splits["train_s3"].processes[p].weights[:, 0])[0] for p in procs}
    chk = sum(T.values()) / np.maximum(b_nom.bkg_templates[0], 1e-12)
    print(f"[fc] {len(edges)-1} bins; template check (should be 1): {chk.min():.3f}..{chk.max():.3f}", flush=True)
    H = b_nom.hh_templates[0]  # (3, B) basis
    names = procs + ["HH"]
    sg = np.array([sig.get(n, 0.0) for n in names])
    _, kl_grid, _ = make_theta_grid(prior, n_mu=3, n_kl=61)
    dk = float(kl_grid[1] - kl_grid[0])
    c = np.stack(hh_reweight_coefficients(kl_grid), axis=-1)  # (K, 3)
    hh_k = c @ H  # (K, B)
    Tm = np.stack([T[p] for p in procs])  # (P, B)

    def expected(z, k):  # z: (P+1,) log-multipliers -> (B,)
        mult = np.exp(sg * z)
        return mult[:-1] @ Tm + mult[-1] * hh_k[k]

    res = {}
    for mname, shift in MODES.items():
        z_true = np.array([np.log(shift.get(n, 1.0)) / sg[i] if sg[i] > 0 else 0.0 for i, n in enumerate(names)])
        for klt in KL_TRUE:
            kt = int(np.argmin(np.abs(kl_grid - klt)))
            n_obs = expected(z_true, kt)
            nll = {}
            for kind in ("profiled", "stat_only"):
                v = np.empty(len(kl_grid))
                for k in range(len(kl_grid)):
                    if kind == "stat_only":
                        z = z_true
                        m = expected(z, k)
                        v[k] = float(np.sum(m - n_obs * np.log(np.maximum(m, 1e-12))))
                    else:
                        def f(z):
                            m = expected(z, k)
                            return float(np.sum(m - n_obs * np.log(np.maximum(m, 1e-12))) + 0.5 * np.sum((z - z_true) ** 2 * (sg > 0)))
                        v[k] = minimize(f, z_true, method="L-BFGS-B").fun
                q = 2.0 * (v - v.min())
                nll[kind] = {"len68": float((q <= 1.0).sum() * dk), "len95": float((q <= 3.84).sum() * dk)}
            res[f"{mname}/{klt:g}"] = nll
        print(f"[fc] {mname} {time.time()-t0:.0f}s", flush=True)
    summ = {m: {kind: {lv: float(np.mean([res[f"{m}/{k:g}"][kind][lv] for k in KL_TRUE])) for lv in ("len68", "len95")}
                for kind in ("profiled", "stat_only")} for m in MODES}
    (out / "forecast.json").write_text(json.dumps({"kl_true": KL_TRUE, "per_point": res, "mean": summ}, indent=2))
    for m in MODES:
        print(m, json.dumps(summ[m]))
    print(f"[fc] done {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
