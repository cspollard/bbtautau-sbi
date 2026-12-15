"""How strong, and how variable, is the nominal-only classifier baseline? Calibrated kl intervals over classifier seeds.

Plan item 1 of findings/PAIRSvsClassifier.md. The baseline is the standard analysis ingredient: a binary S-vs-B
classifier trained once at kappa_lambda = 1 and nominal nuisances, turned into an 8-bin template fit (same
BinnedClassifierNuisanceModel as run_kl_belt_shifts.py). Two training recipes, N seeds each:
  short  the recipe used so far: 30 epochs x 150 batches x 512 events, patience 10, one 4096-event validation batch;
  long   converged recipe: up to --long-epochs x --long-batches x --long-batch-size events, patience --long-patience,
         validation on a fixed batch of --long-val-size events (best-validation weights kept).
For every classifier two statistics are scored on the SAME toys as PAIRS: binned_marg (nuisance-marginalised over
--n-draws prior draws) and binned_nom (nominal templates). Belts and validation follow run_kl_belt_shifts.py
(HPD level of the truth, per-true-kl quantile on TEST-pool toys, validation on VAL-pool toys), at nominal nuisances
only by default (--modes nominal,ttbar+30%,DY+30% selects more).

Requires: <output-dir>/checkpoints/config.json and stage3_best.pt (the trained PAIRS run, e.g. outputs/mu15_lr3) and
the cached MC processes of its data config.
Outputs (<output-dir>/kl_baseline_seeds/): clf_<recipe>_s<seed>.pt (classifier weights) and .json (training info),
  kl_baseline_seeds.json  per (mode, true kl, method, level): coverage, median set length; per-method mean length.
Example: cd inference && uv run python run_kl_baseline_seeds.py --device mps --output-dir outputs/mu15_lr3 > outputs/mu15_lr3/kl_baseline_seeds.log
Finding: findings/PAIRSvsClassifier.md
"""
from __future__ import annotations

import argparse, json, time
from pathlib import Path

import numpy as np
import torch

import run_z0_map as zm
from run_kl_belt import hpd_level
from pairs_bbtautau.benchmarks import (BinnedClassifierNuisanceModel, NominalClassifier, make_theta_grid,
                                       sample_full_test_sets, train_nominal_classifier)
from pairs_bbtautau.config import PairsConfig, resolve_device, seed_everything
from pairs_bbtautau.data import build_splits, load_or_build_process_cache
from pairs_bbtautau.physics import EventSource, ProcessSampler, StatOnlyNuisanceModel, UniformPrior2D, build_nuisance_model
from pairs_bbtautau.stages import _embed_split, load_checkpoint
from run_binned_classifier import _pairs_logpost_grid
from run_z0_comparison import counts_for, per_set_sums

LEVELS = (0.68, 0.95)
KL_TRUE = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
ALL_MODES = {"nominal": {}, "ttbar+30%": {"top": 1.3}, "DY+30%": {"DYbb": 1.3}}


def get_classifier(recipe, seed, args, splits, cfg, device, outdir):
    """Train (or load) one classifier; returns (classifier, info)."""
    stem = outdir / f"clf_{recipe}_s{seed}"
    if recipe == "short":
        kw = dict(epochs=30, batches_per_epoch=150, batch_size=512, patience=10, val_size=4096)
    else:
        kw = dict(epochs=args.long_epochs, batches_per_epoch=args.long_batches, batch_size=args.long_batch_size,
                  patience=args.long_patience, val_size=args.long_val_size)
    src = EventSource(splits["train_s1"], hh_k_factor=cfg.data.hh_k_factor)
    if stem.with_suffix(".pt").exists() and stem.with_suffix(".json").exists():
        clf = NominalClassifier(src.jet_dim, src.evt_dim, cfg.model).to(device)
        clf.load_state_dict(torch.load(stem.with_suffix(".pt"), map_location=device))
        clf.featurizer = src.featurizer
        return clf, json.loads(stem.with_suffix(".json").read_text())
    t0 = time.time()
    seed_everything(seed)
    clf = train_nominal_classifier(splits["train_s1"], splits["val"], cfg.model, device, hh_k_factor=cfg.data.hh_k_factor,
                                   seed=seed, **kw)
    info = dict(clf.train_info, recipe=recipe, seed=seed, seconds=time.time() - t0)
    stem.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in clf.state_dict().items()}, stem.with_suffix(".pt"))
    stem.with_suffix(".json").write_text(json.dumps(info, indent=2))
    print(f"[seeds] trained {recipe} s{seed}: {info}", flush=True)
    return clf, info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, default=Path("outputs/mu15_lr3"))
    ap.add_argument("--recipes", default="short,long")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--long-epochs", type=int, default=60)
    ap.add_argument("--long-batches", type=int, default=200)
    ap.add_argument("--long-batch-size", type=int, default=2048)
    ap.add_argument("--long-patience", type=int, default=8)
    ap.add_argument("--long-val-size", type=int, default=32768)
    ap.add_argument("--train-only", action="store_true", help="train/save the classifiers and stop")
    ap.add_argument("--modes", default="nominal")
    ap.add_argument("--n-cal", type=int, default=400)
    ap.add_argument("--n-val", type=int, default=300)
    ap.add_argument("--n-draws", type=int, default=256)
    ap.add_argument("--group", type=int, default=10)
    ap.add_argument("--seed", type=int, default=321)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    t0 = time.time()
    device = resolve_device(a.device)
    cfg = PairsConfig.load_json(a.output_dir / "checkpoints" / "config.json")
    cfg.output_dir = a.output_dir
    out = a.output_dir / "kl_baseline_seeds"
    out.mkdir(exist_ok=True)
    prior = UniformPrior2D(cfg.prior)
    splits, fstats = build_splits(load_or_build_process_cache(cfg.data), cfg.data)
    modes = {m: ALL_MODES[m] for m in a.modes.split(",")}

    clfs, infos = {}, {}
    for recipe in a.recipes.split(","):
        for s in range(1, a.seeds + 1):
            clfs[f"{recipe}_s{s}"], infos[f"{recipe}_s{s}"] = get_classifier(recipe, s, a, splits, cfg, device, out)
    if a.train_only:
        return

    model, _ = load_checkpoint(a.output_dir / "checkpoints" / "stage3_best.pt", cfg, prior, device)
    model.eval()
    nuis = build_nuisance_model(cfg.nuisance)
    tmpl_stat = ProcessSampler(splits["train_s3"], StatOnlyNuisanceModel(), hh_k_factor=cfg.data.hh_k_factor, feature_stats=fstats)
    tmpl_marg = ProcessSampler(splits["train_s3"], nuis, hh_k_factor=cfg.data.hh_k_factor, feature_stats=fstats)
    kw = dict(n_bins=25, min_sb_per_bin=0.5, max_bkg_mc_rel_err=0.2, seed=a.seed)
    stats = {}  # method name -> (model, scores per pool)
    pools = {}
    for name in ("test", "val"):
        emb = _embed_split(model, splits[name], device=device, batch_size=2048)
        pools[name] = (ProcessSampler(splits[name], nuis, hh_k_factor=cfg.data.hh_k_factor), emb)
    for cname, clf in clfs.items():
        b_nom = BinnedClassifierNuisanceModel(clf, tmpl_stat, fstats, StatOnlyNuisanceModel(), device, n_nuis_samples=1, **kw)
        b_marg = BinnedClassifierNuisanceModel(clf, tmpl_marg, fstats, nuis, device, n_nuis_samples=a.n_draws, **kw)
        fy = {nm: {q: b_nom.transform_scores(clf.score_pool(pool, device).astype(np.float64))
                   for q, pool in splits[nm].processes.items()} for nm in ("test", "val")}
        stats[f"binned_marg/{cname}"] = (b_marg, fy, b_nom.bin_edges)
        stats[f"binned_nom/{cname}"] = (b_nom, fy, b_nom.bin_edges)
        infos[cname]["n_bins"] = int(b_nom.n_bins)
        print(f"[seeds] templates {cname}: {b_nom.n_bins} bins", flush=True)
    methods = ["pairs"] + list(stats)
    _, kl_grid, _ = make_theta_grid(prior, n_mu=3, n_kl=61)
    dk = float(kl_grid[1] - kl_grid[0])
    mu1 = np.array([1.0])
    ix = lambda k: int(np.argmin(np.abs(kl_grid - k)))  # noqa: E731
    print(f"[seeds] setup {time.time()-t0:.0f}s, {len(methods)} statistics", flush=True)

    def toys(pool, kl, n, mode, rng):
        base, emb = pools[pool]
        lps = {m: [] for m in methods}
        for g in range(0, n, a.group):
            mm = min(a.group, n - g)
            ds = sample_full_test_sets(zm.with_psi(base, modes[mode]), prior, fstats, 0, rng, fixed_theta=np.tile([1.0, kl], (mm, 1)))
            tb = (per_set_sums(ds, emb) / np.maximum(ds.n_events.astype(np.float64), 1.0)[:, None]).astype(np.float32)
            lps["pairs"].append(_pairs_logpost_grid(model, tb, ds.n_events, mu1, kl_grid, device, batch_size=64)[:, 0, :])
            for m, (bm, fy, edges) in stats.items():
                cnt = counts_for(ds, fy[pool], edges)
                lps[m].append(bm.log_likelihood_grid(cnt, mu1, kl_grid, include_mc_stat=True)[:, 0, :])
        return {m: np.concatenate(v) for m, v in lps.items()}

    rng = np.random.default_rng(a.seed)
    belts = {}
    for mode in modes:
        hs = {m: [] for m in methods}
        for kl in KL_TRUE:
            tt = toys("test", kl, a.n_cal, mode, rng)
            for m in methods:
                hs[m].append(hpd_level(tt[m])[:, ix(kl)])
            print(f"[seeds] belt {mode} kl={kl:g} {time.time()-t0:.0f}s", flush=True)
        belts[mode] = {m: {lv: np.array([np.quantile(h, lv) for h in hs[m]]) for lv in LEVELS} for m in methods}

    res = {}
    for dmode in modes:
        for kl in KL_TRUE:
            vv = toys("val", kl, a.n_val, dmode, rng)
            for m in methods:
                h = hpd_level(vv[m])
                for lv in LEVELS:
                    ac = np.interp(kl_grid, KL_TRUE, belts[dmode][m][lv])
                    ins = h <= ac[None, :]
                    res[f"{dmode}/{kl:g}/{m}/{lv}"] = {"cov": float(np.mean(ins[:, ix(kl)])), "width": float(np.median(ins.sum(1) * dk)),
                                                      "uncal_cov": float(np.mean(h[:, ix(kl)] <= lv))}
            print(f"[seeds] validated {dmode} kl={kl:g} {time.time()-t0:.0f}s", flush=True)

    summary = {}
    for dmode in modes:
        for m in methods:
            for lv in LEVELS:
                w = np.array([res[f"{dmode}/{k:g}/{m}/{lv}"]["width"] for k in KL_TRUE])
                c = np.array([res[f"{dmode}/{k:g}/{m}/{lv}"]["cov"] for k in KL_TRUE])
                summary[f"{dmode}/{m}/{lv}"] = {"mean_len": float(w.mean()), "mean_cov": float(c.mean()), "min_cov": float(c.min())}
    (out / "kl_baseline_seeds.json").write_text(json.dumps(
        {"kl_true": KL_TRUE, "levels": LEVELS, "args": vars(a) | {"output_dir": str(a.output_dir)}, "classifiers": infos,
         "summary": summary, "validation": res}, indent=2, default=str))
    print(f"[seeds] done {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
