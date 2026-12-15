"""Profiled binned baseline and supremum-over-nuisance belts: calibrated kl intervals at mu = 1.

Plan item 2 (and 2b) of findings/PAIRSvsClassifier.md. Statistics, all scored on the SAME toys:
  pairs     PAIRS flow posterior on the mu = 1 line, test statistic = HPD level h of the hypothesised kl;
  marg      nominal-only classifier, 8-bin template likelihood marginalised over --n-draws prior draws of the rate
            nuisances (as in run_kl_belt_shifts.py), statistic = HPD level h;
  prof      same classifier and bins, rate nuisances (top, ZH, higgs, DYbb, HH; log-normal constraints with the
            widths of the PAIRS training prior) PROFILED, plain Poisson, statistic = profile likelihood ratio
            t(kl) = 2 [max_kl' l_prof(kl') - l_prof(kl)] (kl' on the grid), mu fixed at 1.
Set membership is "statistic(kl) <= threshold(kl)" for all three (smaller = more compatible).

Nuisance settings ("modes"): a 3 x 3 grid of top and DYbb rate multipliers exp(a sigma) with a in {-1, 0, 1}
(other nuisances nominal), plus "prior" (all five rates drawn from their prior, one draw per group of toys).
Three belts per statistic, each applied to every mode's validation toys (VAL pool; belts from TEST-pool toys):
  own    the belt calibrated at that mode's own nuisance values (nuisance known);
  sup    per true kl, the most conservative threshold over the 9 grid modes (frequentist, covers every grid point);
  prior  the belt calibrated on the "prior" mode (prior-predictive; coverage averaged over the nuisance prior).

Requires: <output-dir>/checkpoints/{config.json, stage3_best.pt} (PAIRS run) and the classifier written by
run_kl_baseline_seeds.py (<output-dir>/kl_baseline_seeds/clf_<--clf>.{pt,json}); falls back to training it.
Outputs (<output-dir>/kl_profile_sup/): kl_profile_sup.json.
Example: cd inference && uv run python run_kl_profile_sup.py --device mps --output-dir outputs/mu15_lr3 > outputs/mu15_lr3/kl_profile_sup.log
Finding: findings/PAIRSvsClassifier.md
"""
from __future__ import annotations

import argparse, json, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import run_z0_map as zm
from run_kl_baseline_seeds import get_classifier
from run_kl_belt import hpd_level
from pairs_bbtautau.benchmarks import BinnedClassifierNuisanceModel, make_theta_grid, sample_full_test_sets
from pairs_bbtautau.config import PairsConfig, resolve_device
from pairs_bbtautau.data import build_splits, load_or_build_process_cache
from pairs_bbtautau.physics import ProcessSampler, StatOnlyNuisanceModel, UniformPrior2D, build_nuisance_model, hh_reweight_coefficients
from pairs_bbtautau.profile_fit import profile_loglik
from pairs_bbtautau.stages import _embed_split, load_checkpoint
from run_binned_classifier import _pairs_logpost_grid
from run_z0_comparison import counts_for, per_set_sums

LEVELS = (0.68, 0.95)
KL_TRUE = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
METHODS = ["pairs", "marg", "prof"]
AS = (-1, 0, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, default=Path("outputs/mu15_lr3"))
    ap.add_argument("--clf", default="long_s1", help="classifier stem in kl_baseline_seeds/, <recipe>_s<seed>")
    ap.add_argument("--n-cal", type=int, default=300)
    ap.add_argument("--n-val", type=int, default=200)
    ap.add_argument("--n-draws", type=int, default=256)
    ap.add_argument("--group", type=int, default=10)
    ap.add_argument("--sigma-box", type=float, default=1.0, help="grid half-width in units of the log-normal sigma")
    ap.add_argument("--seed", type=int, default=321)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    t0 = time.time()
    device = resolve_device(a.device)
    cfg = PairsConfig.load_json(a.output_dir / "checkpoints" / "config.json")
    cfg.output_dir = a.output_dir
    out = a.output_dir / "kl_profile_sup"
    out.mkdir(exist_ok=True)
    prior = UniformPrior2D(cfg.prior)
    splits, fstats = build_splits(load_or_build_process_cache(cfg.data), cfg.data)
    recipe, seed = a.clf.rsplit("_s", 1)
    clf, clf_info = get_classifier(recipe, int(seed), SimpleNamespace(long_epochs=60, long_batches=200, long_batch_size=2048,
                                   long_patience=8, long_val_size=32768), splits, cfg, device, a.output_dir / "kl_baseline_seeds")
    model, _ = load_checkpoint(a.output_dir / "checkpoints" / "stage3_best.pt", cfg, prior, device)
    model.eval()
    nuis = build_nuisance_model(cfg.nuisance)
    sig = cfg.nuisance.log_sigmas
    tmpl_stat = ProcessSampler(splits["train_s3"], StatOnlyNuisanceModel(), hh_k_factor=cfg.data.hh_k_factor, feature_stats=fstats)
    tmpl_marg = ProcessSampler(splits["train_s3"], nuis, hh_k_factor=cfg.data.hh_k_factor, feature_stats=fstats)
    kw = dict(n_bins=25, min_sb_per_bin=0.5, max_bkg_mc_rel_err=0.2, seed=a.seed)
    b_nom = BinnedClassifierNuisanceModel(clf, tmpl_stat, fstats, StatOnlyNuisanceModel(), device, n_nuis_samples=1, **kw)
    b_marg = BinnedClassifierNuisanceModel(clf, tmpl_marg, fstats, nuis, device, n_nuis_samples=a.n_draws, **kw)
    edges = b_nom.bin_edges

    # per-process nominal templates (train_s3 pool) for the profiled fit; must add up to the classifier-fit template
    bkgs = list(cfg.data.backgrounds)
    t_bkg = np.stack([np.histogram(b_nom.transform_scores(clf.score_pool(splits["train_s3"].processes[b], device).astype(np.float64)),
                                   bins=edges, weights=splits["train_s3"].processes[b].weights[:, 0])[0] for b in bkgs])
    assert np.allclose(t_bkg.sum(0), b_nom.bkg_templates[0], rtol=1e-6), "process templates do not add up"
    _, kl_grid, _ = make_theta_grid(prior, n_mu=3, n_kl=61)
    c = np.stack(hh_reweight_coefficients(kl_grid), axis=-1)          # (K, 3)
    h_kl = c @ b_nom.hh_templates[0]                                   # (K, B)
    sigma_vec = np.array([sig[b] for b in bkgs] + [sig["HH"]])
    dk = float(kl_grid[1] - kl_grid[0])
    mu1 = np.array([1.0])
    ix = lambda k: int(np.argmin(np.abs(kl_grid - k)))  # noqa: E731

    pools = {}
    for name in ("test", "val"):
        emb = _embed_split(model, splits[name], device=device, batch_size=2048)
        fy = {q: b_nom.transform_scores(clf.score_pool(pool, device).astype(np.float64)) for q, pool in splits[name].processes.items()}
        pools[name] = (ProcessSampler(splits[name], nuis, hh_k_factor=cfg.data.hh_k_factor), emb, fy)
    grid_modes = {f"top{ta:+d}_DY{da:+d}": {"top": float(np.exp(ta * a.sigma_box * sig["top"])), "DYbb": float(np.exp(da * a.sigma_box * sig["DYbb"]))}
                  for ta in AS for da in AS}
    modes = list(grid_modes) + ["prior"]
    print(f"[sup] setup {time.time()-t0:.0f}s; classifier {a.clf} ({b_nom.n_bins} bins); {len(modes)} modes", flush=True)

    def toys(pool, kl, n, mode, rng):
        base, emb, fy = pools[pool]
        stats = {m: [] for m in METHODS}
        for g in range(0, n, a.group):
            mm = min(a.group, n - g)
            psi = grid_modes[mode] if mode != "prior" else {p: float(np.exp(s * rng.normal())) for p, s in sig.items() if s > 0}
            ds = sample_full_test_sets(zm.with_psi(base, psi), prior, fstats, 0, rng, fixed_theta=np.tile([1.0, kl], (mm, 1)))
            tb = (per_set_sums(ds, emb) / np.maximum(ds.n_events.astype(np.float64), 1.0)[:, None]).astype(np.float32)
            lp_pairs = _pairs_logpost_grid(model, tb, ds.n_events, mu1, kl_grid, device, batch_size=64)[:, 0, :]
            cnt = counts_for(ds, fy, edges)
            lp_marg = b_marg.log_likelihood_grid(cnt, mu1, kl_grid, include_mc_stat=True)[:, 0, :]
            ll = profile_loglik(cnt, t_bkg, h_kl, sigma_vec)
            stats["pairs"].append(hpd_level(lp_pairs))
            stats["marg"].append(hpd_level(lp_marg))
            stats["prof"].append(2.0 * (ll.max(axis=1, keepdims=True) - ll))
        return {m: np.concatenate(v) for m, v in stats.items()}

    rng = np.random.default_rng(a.seed)
    thr = {m: {k: {lv: np.zeros(len(KL_TRUE)) for lv in LEVELS} for k in METHODS} for m in modes}   # [mode][method][level][kl_idx]
    val = {}
    for mode in modes:
        for i, kl in enumerate(KL_TRUE):
            tt = toys("test", kl, a.n_cal, mode, rng)
            for k in METHODS:
                for lv in LEVELS:
                    thr[mode][k][lv][i] = np.quantile(tt[k][:, ix(kl)], lv)
            val[(mode, kl)] = toys("val", kl, a.n_val, mode, rng)
        print(f"[sup] mode {mode} done {time.time()-t0:.0f}s", flush=True)

    belts = {}   # belt name -> per mode threshold arrays (kl_idx) per method/level
    for m in modes:
        belts[("own", m)] = thr[m]
    sup = {k: {lv: np.max([thr[m][k][lv] for m in grid_modes], axis=0) for lv in LEVELS} for k in METHODS}
    prior_b = thr["prior"]
    res = {}
    for dmode in modes:
        for bname, bthr in (("own", thr[dmode]), ("sup", sup), ("prior", prior_b)):
            for k in METHODS:
                for lv in LEVELS:
                    ac = np.interp(kl_grid, KL_TRUE, bthr[k][lv])
                    cov, wid = [], []
                    for kl in KL_TRUE:
                        s = val[(dmode, kl)][k]
                        ins = s <= ac[None, :]
                        cov.append(float(np.mean(ins[:, ix(kl)])))
                        wid.append(float(np.median(ins.sum(1) * dk)))
                    res[f"{dmode}/{bname}/{k}/{lv}"] = {"cov": cov, "width": wid}
    summ = {key: {"mean_len": float(np.mean(v["width"])), "mean_cov": float(np.mean(v["cov"])), "min_cov": float(np.min(v["cov"]))}
            for key, v in res.items()}
    (out / "kl_profile_sup.json").write_text(json.dumps(
        {"kl_true": KL_TRUE, "levels": LEVELS, "modes": {m: grid_modes.get(m) for m in modes}, "classifier": clf_info,
         "args": vars(a) | {"output_dir": str(a.output_dir)}, "summary": summ, "results": res}, indent=2, default=str))
    print(f"[sup] done {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
