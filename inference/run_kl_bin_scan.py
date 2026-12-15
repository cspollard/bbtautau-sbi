"""Binning scan for the profiled baseline (Barlow-Beeston fit): choose the number of classifier bins fairly.

The final comparison (run_kl_matched.py) uses calibration toys from the TEST pool and validation toys from the VAL pool.
The bin count is chosen here using the TEST pool only (calibration toys and, with fresh draws, evaluation toys), so the
VAL-pool coverage / length numbers of the final comparison are not tuned on. PAIRS is not involved.

For each classifier seed and each merging setting ``min_sb:max_err`` in --settings (min expected s+b events per bin and cap on the
relative MC error of the total background per bin; the cap is never above the 30% requirement, tighter caps -> fewer bins) the same toy datasets are re-binned:
belt thresholds from n_cal toys per true kl (level grid), coverage and median interval length on n_eval fresh toys, and the
length interpolated at mean coverage 0.68 (coverage-matched, same construction as run_kl_matched.py). Toys use the same
treatment as the final comparison: rate nuisances at the mode setting and a Poisson bootstrap of the toy pool per group of toys
(MC-statistical fluctuation of the truth). The template figure for every binning is written next to the json.

Example: cd inference && uv run python run_kl_bin_scan.py --device mps --clf-seeds 1,2,3
Output : outputs/mu15_lr3/kl_bin_scan/bin_scan.json, profile_templates_s<seed>_minsb<value>.png/.json
Finding: findings/PAIRSvsClassifier.md (section 4.7)
"""
from __future__ import annotations

import argparse, json, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import run_z0_map as zm
from run_kl_baseline_seeds import get_classifier
from run_kl_matched import LEVELS, with_mc_bootstrap
from pairs_bbtautau.benchmarks import BinnedClassifierNuisanceModel, make_theta_grid, sample_full_test_sets
from pairs_bbtautau.config import PairsConfig, resolve_device
from pairs_bbtautau.data import build_splits, load_or_build_process_cache
from pairs_bbtautau.physics import ProcessSampler, StatOnlyNuisanceModel, UniformPrior2D, hh_reweight_coefficients
from pairs_bbtautau.profile_fit import bb_tau, emit_template_figure, profile_loglik
from run_z0_comparison import counts_for


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, default=Path("outputs/mu15_lr3"))
    ap.add_argument("--clf-seeds", default="1,2,3")
    ap.add_argument("--settings", default="0.5:0.3,0.5:0.2,0.5:0.15,0.5:0.1,0.5:0.07,2:0.05,4:0.04", help="comma list of min_sb:max_mc_rel_err merging settings (error cap never above the 30%% requirement)")
    ap.add_argument("--n-fine-bins", type=int, default=60)
    ap.add_argument("--kl-true", default="-1,1,3,5")
    ap.add_argument("--modes", default="nominal,DY+30%")
    ap.add_argument("--n-cal", type=int, default=300)
    ap.add_argument("--n-eval", type=int, default=300)
    ap.add_argument("--group", type=int, default=10)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--no-bb", action="store_true")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    t0 = time.time()
    device = resolve_device(a.device)
    cfg = PairsConfig.load_json(a.output_dir / "checkpoints" / "config.json")
    prior = UniformPrior2D(cfg.prior)
    splits, fstats = build_splits(load_or_build_process_cache(cfg.data), cfg.data)
    sig = cfg.nuisance.log_sigmas
    kl_true = [float(v) for v in a.kl_true.split(",")]
    settings = [tuple(float(x) for x in v.split(":")) for v in a.settings.split(",")]
    assert all(e <= 0.30 + 1e-9 for _, e in settings)
    modes = a.modes.split(",")
    grid_modes = {"nominal": {}, "ttbar+30%": {"top": 1.3}, "DY+30%": {"DYbb": 1.3}}
    out = a.output_dir / "kl_bin_scan"
    out.mkdir(exist_ok=True)
    _, kl_grid, _ = make_theta_grid(prior, n_mu=3, n_kl=61)
    c = np.stack(hh_reweight_coefficients(kl_grid), axis=-1)
    ix = lambda k: int(np.argmin(np.abs(kl_grid - k)))  # noqa: E731
    dk = float(kl_grid[1] - kl_grid[0])
    bkgs = list(cfg.data.backgrounds)
    sigma_vec = np.array([sig[b] for b in bkgs] + [sig["HH"]])
    base = ProcessSampler(splits["test"], StatOnlyNuisanceModel(), hh_k_factor=cfg.data.hh_k_factor)
    tmpl_stat = ProcessSampler(splits["train_s3"], StatOnlyNuisanceModel(), hh_k_factor=cfg.data.hh_k_factor, feature_stats=fstats)
    res = {}
    for cs in [int(s) for s in a.clf_seeds.split(",")]:
        clf, _ = get_classifier("long", cs, SimpleNamespace(long_epochs=60, long_batches=200, long_batch_size=2048, long_patience=8, long_val_size=32768),
                                splits, cfg, device, a.output_dir / "kl_baseline_seeds")
        cfgs = []
        for ms, err in settings:
            b = BinnedClassifierNuisanceModel(clf, tmpl_stat, fstats, StatOnlyNuisanceModel(), device, n_nuis_samples=1,
                                              n_bins=a.n_fine_bins, min_sb_per_bin=ms, max_bkg_mc_rel_err=err, seed=a.seed)
            e = b.bin_edges
            sc = lambda p: b.transform_scores(clf.score_pool(p, device).astype(np.float64))  # noqa: E731
            tp = splits["train_s3"].processes
            t_bkg = np.stack([np.histogram(sc(tp[x]), bins=e, weights=tp[x].weights[:, 0])[0] for x in bkgs])
            w2 = np.stack([np.histogram(sc(tp[x]), bins=e, weights=tp[x].weights[:, 0] ** 2)[0] for x in bkgs])
            h_kl = c @ b.hh_templates[0]
            w2h = np.einsum("ka,kc,acb->kb", c, c, b.hh_w2_templates[0])
            show = [1.0, 3.0, -1.0]
            emit_template_figure(out / f"profile_templates_s{cs}_minsb{ms:g}_err{err:g}.png", e, bkgs, t_bkg, w2, show, np.stack([h_kl[ix(k)] for k in show]),
                                 np.stack([w2h[ix(k)] for k in show]), max_rel_err=err, title=f"classifier long_s{cs}, min s+b {ms:g}, max MC err {err:g}: {b.n_bins} bins")
            fy = {q: b.transform_scores(clf.score_pool(pool, device).astype(np.float64)) for q, pool in splits["test"].processes.items()}
            cfgs.append(dict(ms=ms, err=err, edges=e, t_bkg=t_bkg, h_kl=h_kl, tau=None if a.no_bb else bb_tau(t_bkg, w2, h_kl, w2h), fy=fy, n_bins=b.n_bins))
        print(f"[scan] seed {cs}: bins per setting {[((c_['ms'], c_['err']), c_['n_bins']) for c_ in cfgs]}  {time.time()-t0:.0f}s", flush=True)
        stats = {(m, kl, role): [[] for _ in cfgs] for m in modes for kl in kl_true for role in ("cal", "eval")}
        for mi, mode in enumerate(modes):
            for ki, kl in enumerate(kl_true):
                for role, n in (("cal", a.n_cal), ("eval", a.n_eval)):
                    rng = np.random.default_rng(np.random.SeedSequence([a.seed, mi, ki, 0 if role == "cal" else 1]))   # same toys for every classifier seed / binning
                    for g in range(0, n, a.group):
                        mm = min(a.group, n - g)
                        smp = with_mc_bootstrap(zm.with_psi(base, grid_modes[mode]), rng)
                        ds = sample_full_test_sets(smp, prior, fstats, 0, rng, fixed_theta=np.tile([1.0, kl], (mm, 1)))
                        for j, cf in enumerate(cfgs):
                            cnt = counts_for(ds, cf["fy"], cf["edges"])
                            ll = profile_loglik(cnt, cf["t_bkg"], cf["h_kl"], sigma_vec, tau=cf["tau"])
                            stats[(mode, kl, role)][j].append(2.0 * (ll.max(axis=1, keepdims=True) - ll))
            print(f"[scan] seed {cs} mode {mode} toys done {time.time()-t0:.0f}s", flush=True)
        for mode in modes:
            for j, cf in enumerate(cfgs):
                cov_l, len_l = [], []
                for lv in LEVELS:
                    thr = np.array([np.quantile(np.concatenate(stats[(mode, kl, "cal")][j])[:, ix(kl)], lv) for kl in kl_true])
                    ac = np.interp(kl_grid, kl_true, thr)
                    cov, wid = [], []
                    for kl in kl_true:
                        ins = np.concatenate(stats[(mode, kl, "eval")][j]) <= ac[None, :]
                        cov.append(float(np.mean(ins[:, ix(kl)]))); wid.append(float(np.median(ins.sum(1) * dk)))
                    cov_l.append(float(np.mean(cov))); len_l.append(float(np.mean(wid)))
                cm = np.maximum.accumulate(np.array(cov_l))
                lvl = float(np.interp(0.68, cm, np.array(LEVELS)))
                res[f"s{cs}/{mode}/minsb{cf['ms']:g}_err{cf['err']:g}"] = {"n_bins": cf["n_bins"], "level": lvl, "length68": float(np.interp(lvl, LEVELS, len_l)),
                                                          "mean_cov_at_nominal_level": float(np.interp(0.68, LEVELS, cov_l))}
        (out / "bin_scan.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(a).items()}, "results": res}, indent=1))
    print("\nlength68 (coverage-matched, TEST-pool toys) by merging setting; mean over classifier seeds and modes")
    for ms, err in settings:
        keys = [k for k in res if k.endswith(f"minsb{ms:g}_err{err:g}")]
        print(f"min_sb {ms:4g} err<={err:4g}: bins {np.mean([res[k]['n_bins'] for k in keys]):5.1f}  length {np.mean([res[k]['length68'] for k in keys]):.2f}  " +
              "  ".join(f"{m}: {np.mean([res[k]['length68'] for k in keys if f'/{m}/' in k]):.2f}" for m in modes))
    print(f"[scan] done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
