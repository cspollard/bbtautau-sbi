"""Compare PAIRS with a binned ln(1+s/b) analysis built on a nominal-point classifier.

Reads (from a finished ``run_pipeline.py`` run, ``--output-dir``): checkpoints/config.json
(lumi, k-factor, prior, data paths, model size, nuisance config), checkpoints/stage3_best.pt
and stage2_cache/agg_test.pt, plus the CSV/.npz data described in the config.

Method: trains a ``NominalClassifier`` (or, with ``--reference PATH``, loads a pretrained
``ReferenceRatioEnsemble`` scorer, recorded as ``_meta.classifier``) (HH at kl=1 vs background) on train_s1 (validated on
val) at the nominal nuisance point, builds a ``BinnedClassifierNuisanceModel`` (templates from
train_s3: ``--n-bins`` equal-width bins of ln(1+s/b) up to the 98th percentile of signal scores,
merged from the top until every bin has >= ``--min-sb-per-bin`` expected S+B events; moment-matched
Gamma-Poisson MC-stat terms unless ``--no-mc-stat``) and evaluates PAIRS and the binned fit on
identical test-split datasets:
  * "prior" sets: theta from the PAIRS ``agg_test`` draws (events re-sampled). Reports test NLL,
                  RMAE and ACAUC (2D HPD, mu and kl marginals); PAIRS is also reported on the
                  cached ``agg_test``.
  * "null"  sets: mu = 0, kl ~ prior; the kl-marginalised p(mu|X) on the grid gives q0, which
                  is used to calibrate Z0 empirically (``calibrate_discovery_significance``).
  * "sm"    sets: mu = 1, kl = 1; calibrated Z0 and 95 percent upper limits mu_95
                  (``compute_mu_upper_limits_and_q0``). Identical treatment for both methods.

Writes ``<output-dir>/binned_classifier/comparison.json`` and
``<output-dir>/binned_classifier/figs/pairs_vs_binned.png``.

Caveat: test datasets are always drawn at the nominal nuisance point (no nuisance shifts of the
data), so for ``norm``/``norm_shape`` runs this is not a test of nuisance robustness.

Examples:
  uv run python run_binned_classifier.py --output-dir outputs/default --device mps
  uv run python run_binned_classifier.py --output-dir outputs/run1 --binned-nuisances config
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.special import logsumexp

from pairs_bbtautau.benchmarks import (
    BinnedClassifierNuisanceModel,
    SampledEventDatasetBatch,
    evaluate_grid_posteriors,
    make_theta_grid,
    sample_full_test_sets,
    get_nominal_scorer,
)
from pairs_bbtautau.config import DEFAULT_INFERENCE_DIR, PairsConfig, resolve_device, seed_everything
from pairs_bbtautau.data import build_splits, load_or_build_process_cache
from pairs_bbtautau.metrics import (
    calibrate_discovery_significance,
    compute_mu_upper_limits_and_q0,
    evaluate_stage3_model,
)
from pairs_bbtautau.physics import ProcessSampler, StatOnlyNuisanceModel, UniformPrior2D, build_nuisance_model
from pairs_bbtautau.stages import _embed_split, load_checkpoint


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_INFERENCE_DIR / "outputs",
                   help="PAIRS run directory (needs checkpoints/config.json, stage3_best.pt, stage2_cache/agg_test.pt).")
    p.add_argument("--n-bins", type=int, default=25, help="Initial number of ln(1+s/b) bins (before merging sparse bins).")
    p.add_argument("--min-sb-per-bin", type=float, default=0.5, help="Minimum expected signal+background events per bin after merging.")
    p.add_argument("--max-bkg-mc-rel-err", type=float, default=0.2,
                   help="Merge bins until the background template's relative MC stat error sqrt(sum w^2)/sum w is at most this (<= 0 disables).")
    p.add_argument("--binned-nuisances", choices=["nominal", "config"], default="nominal",
                   help="'nominal': templates at the nominal nuisance point; 'config': marginalise the saved nuisance model.")
    p.add_argument("--n-nuis-samples", type=int, default=64, help="Nuisance draws when --binned-nuisances config.")
    p.add_argument("--no-mc-stat", action="store_true", help="Plain Poisson instead of Gamma-Poisson MC-stat likelihood.")
    p.add_argument("--clf-epochs", type=int, default=30, help="Nominal-classifier maximum epochs.")
    p.add_argument("--clf-batches", type=int, default=150, help="Nominal-classifier batches per epoch.")
    p.add_argument("--clf-patience", type=int, default=10, help="Nominal-classifier early-stopping patience (epochs).")
    p.add_argument("--n-null-sets", type=int, default=1000, help="Number of null (mu=0) test datasets.")
    p.add_argument("--n-sm-sets", type=int, default=1000, help="Number of SM (mu=1, kl=1) test datasets.")
    p.add_argument("--n-mu-grid", type=int, default=61, help="Posterior grid points in mu_HH.")
    p.add_argument("--n-kl-grid", type=int, default=71, help="Posterior grid points in kappa_lambda.")
    p.add_argument("--eval-samples", type=int, default=1000, help="Posterior samples per dataset for NLL/ACAUC.")
    p.add_argument("--seed", type=int, default=123, help="Global RNG seed.")
    p.add_argument("--reference", type=Path, default=None,
                   help="Pretrained ReferenceRatioEnsemble file (pairs_bbtautau/reference_ratio.py); if given, use its kl=1 scorer instead of training the legacy NominalClassifier.")
    p.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto", help="Torch device.")
    return p.parse_args()


def _observed_counts(
    datasets: SampledEventDatasetBatch, scores: dict[str, np.ndarray], edges: np.ndarray
) -> np.ndarray:
    """Per-dataset histogram of transformed classifier scores of the sampled events."""
    counts = np.zeros((len(datasets.theta), len(edges) - 1), dtype=np.float64)
    for j, idx_map in enumerate(datasets.proc_indices):
        sc = [scores[p][idx] for p, idx in idx_map.items() if len(idx) > 0]
        if sc:
            counts[j] = np.histogram(np.concatenate(sc), bins=edges)[0]
    return counts


def _binned_loglik_grid(
    binned: BinnedClassifierNuisanceModel,
    counts: np.ndarray,
    mu_grid: np.ndarray,
    kl_grid: np.ndarray,
    mc_stat: bool,
    chunk: int = 50,
) -> np.ndarray:
    return np.concatenate(
        [
            binned.log_likelihood_grid(counts[s : s + chunk], mu_grid, kl_grid, include_mc_stat=mc_stat)
            for s in range(0, len(counts), chunk)
        ],
        axis=0,
    )


def _pairs_t_bars(emb: dict[str, np.ndarray], datasets: SampledEventDatasetBatch, dim: int) -> np.ndarray:
    t_bars = np.zeros((len(datasets.theta), dim), dtype=np.float32)
    for j, idx_map in enumerate(datasets.proc_indices):
        parts = [emb[p][idx] for p, idx in idx_map.items() if len(idx) > 0]
        if parts:
            t_bars[j] = np.concatenate(parts, axis=0).mean(axis=0)
    return t_bars


@torch.no_grad()
def _pairs_logpost_grid(
    model, t_bars: np.ndarray, counts: np.ndarray, mu_grid: np.ndarray, kl_grid: np.ndarray,
    device: torch.device, batch_size: int = 32,
) -> np.ndarray:
    """log q(mu, kl | T_bar, N) on the (mu, kl) grid, shape (n_sets, n_mu, n_kl)."""
    mm, kk = np.meshgrid(mu_grid, kl_grid, indexing="ij")
    th = torch.from_numpy(np.stack([mm.ravel(), kk.ravel()], axis=-1)).float().to(device)
    out = []
    for s in range(0, len(t_bars), batch_size):
        tb = torch.from_numpy(t_bars[s : s + batch_size]).float().to(device)
        n = torch.from_numpy(counts[s : s + batch_size]).long().to(device)
        cond = model.build_context(tb, n).unsqueeze(1).expand(-1, th.shape[0], -1)
        lp = model.log_prob_theta(th.unsqueeze(0).expand(tb.shape[0], -1, -1), cond)
        out.append(lp.reshape(tb.shape[0], len(mu_grid), len(kl_grid)).cpu().numpy())
    return np.concatenate(out, axis=0)


def _mu_marginal_logp(log_grid: np.ndarray, kl_grid: np.ndarray) -> np.ndarray:
    """log of the kl-marginalised (trapezoid) density on the mu grid; flat kl prior, shape (n_sets, n_mu)."""
    w = np.ones(len(kl_grid))
    w[0] = w[-1] = 0.5
    return logsumexp(log_grid + np.log(w)[None, None, :], axis=2)


def _summ(res) -> dict[str, float]:
    return {
        "test_nll": res.test_nll,
        "rmae_mu": res.rmae_mu,
        "rmae_kl": res.rmae_kl,
        "acauc_2d_hpd": res.acauc_2d_hpd,
        "acauc_mu_marginal": res.acauc_mu_marginal,
        "acauc_kl_marginal": res.acauc_kl_marginal,
    }


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = resolve_device(args.device)
    cfg = PairsConfig.load_json(args.output_dir / "checkpoints" / "config.json")
    cfg.output_dir = args.output_dir
    print(
        f"[binned] Loaded {args.output_dir / 'checkpoints' / 'config.json'} (lumi={cfg.data.lumi_pb_inv}, "
        f"k_factor={cfg.data.hh_k_factor}, nuisances={cfg.nuisance.mode}); device={device}"
    )
    if cfg.nuisance.mode != "stat_only":
        print("[binned][WARNING] PAIRS was trained with nuisances, but test datasets here are drawn at the nominal point.")
    prior = UniformPrior2D(cfg.prior)

    processes = load_or_build_process_cache(cfg.data)
    splits, feature_stats = build_splits(processes, cfg.data)
    test_sampler = ProcessSampler(splits["test"], hh_k_factor=cfg.data.hh_k_factor)

    # ---- PAIRS model and embeddings -------------------------------------------------
    model, _ = load_checkpoint(args.output_dir / "checkpoints" / "stage3_best.pt", cfg, prior, device)
    model.eval()
    emb_test = _embed_split(model, splits["test"], device=device, batch_size=2048)

    # ---- Nominal classifier + binned model --------------------------------------------
    clf, clf_info = get_nominal_scorer(
        args.reference, splits["train_s1"], splits["val"], cfg.model, device, hh_k_factor=cfg.data.hh_k_factor,
        epochs=args.clf_epochs, batches_per_epoch=args.clf_batches, patience=args.clf_patience, seed=args.seed,
    )
    if args.binned_nuisances == "config":
        nuis, n_nuis = build_nuisance_model(cfg.nuisance), args.n_nuis_samples
    else:
        nuis, n_nuis = StatOnlyNuisanceModel(), 1
    tmpl_sampler = ProcessSampler(splits["train_s3"], nuis, hh_k_factor=cfg.data.hh_k_factor, feature_stats=feature_stats)
    binned = BinnedClassifierNuisanceModel(
        clf, tmpl_sampler, feature_stats, nuis, device,
        n_bins=args.n_bins, min_sb_per_bin=args.min_sb_per_bin,
        max_bkg_mc_rel_err=(args.max_bkg_mc_rel_err if args.max_bkg_mc_rel_err > 0 else None), n_nuis_samples=n_nuis, seed=args.seed,
    )
    print(f"[binned] {binned.n_bins} bins after merging (n_bins={args.n_bins}, min_sb_per_bin={args.min_sb_per_bin})")
    test_scores = {
        p: binned.transform_scores(
            clf.score_pool(pool, device)
        )
        for p, pool in splits["test"].processes.items()
    }
    mc_stat = not args.no_mc_stat
    mu_grid, kl_grid, _ = make_theta_grid(prior, n_mu=args.n_mu_grid, n_kl=args.n_kl_grid)

    # ---- Test ensembles -----------------------------------------------------------------
    agg_test = torch.load(args.output_dir / "stage2_cache" / "agg_test.pt", map_location="cpu", weights_only=False)
    theta_prior = np.asarray(agg_test["theta"], dtype=np.float32)
    rng = np.random.default_rng(args.seed + 777)
    ds_prior = sample_full_test_sets(test_sampler, prior, feature_stats, len(theta_prior), rng, fixed_theta=theta_prior)
    kl_null = rng.uniform(prior.low[1], prior.high[1], size=args.n_null_sets)
    ds_null = sample_full_test_sets(
        test_sampler, prior, feature_stats, args.n_null_sets, rng,
        fixed_theta=np.stack([np.zeros(args.n_null_sets), kl_null], axis=-1),
    )
    ds_sm = sample_full_test_sets(
        test_sampler, prior, feature_stats, args.n_sm_sets, rng,
        fixed_theta=np.tile(np.array([1.0, 1.0]), (args.n_sm_sets, 1)),
    )

    # ---- NLL / ACAUC on prior-sampled sets ------------------------------------------------
    results: dict[str, dict] = {}
    pairs_cached = evaluate_stage3_model(
        model, prior, agg_test, device, num_samples=args.eval_samples, num_acauc_levels=cfg.train.eval_acauc_levels
    )
    results["pairs_cached_agg_test"] = _summ(pairs_cached)
    t_bars = _pairs_t_bars(emb_test, ds_prior, cfg.model.embed_dim)
    pairs_res = evaluate_stage3_model(
        model, prior, {"theta": ds_prior.theta, "T_bar": t_bars, "N": ds_prior.n_events}, device,
        num_samples=args.eval_samples, num_acauc_levels=cfg.train.eval_acauc_levels,
    )
    results["pairs"] = _summ(pairs_res)

    ll_prior = _binned_loglik_grid(binned, _observed_counts(ds_prior, test_scores, binned.bin_edges), mu_grid, kl_grid, mc_stat)
    binned_res, _ = evaluate_grid_posteriors(
        ll_prior, ds_prior.theta, ds_prior.n_events, prior, mu_grid, kl_grid,
        num_samples=args.eval_samples, num_acauc_levels=cfg.train.eval_acauc_levels,
        rng=np.random.default_rng(args.seed + 2),
    )
    results["binned_classifier"] = _summ(binned_res)

    # ---- Z0 and mu upper limits ---------------------------------------------------------------
    mu_logp: dict[str, dict[str, np.ndarray]] = {"pairs": {}, "binned_classifier": {}}
    for name, ds in (("null", ds_null), ("sm", ds_sm)):
        ll = _binned_loglik_grid(binned, _observed_counts(ds, test_scores, binned.bin_edges), mu_grid, kl_grid, mc_stat)
        mu_logp["binned_classifier"][name] = _mu_marginal_logp(ll, kl_grid)
        tb = _pairs_t_bars(emb_test, ds, cfg.model.embed_dim)
        lp = _pairs_logpost_grid(model, tb, ds.n_events, mu_grid, kl_grid, device)
        mu_logp["pairs"][name] = _mu_marginal_logp(lp, kl_grid)

    discovery = {}
    for meth, d in mu_logp.items():
        _, q0_null, _ = compute_mu_upper_limits_and_q0(d["null"], mu_grid)
        u95_sm, q0_sm, z_raw_sm = compute_mu_upper_limits_and_q0(d["sm"], mu_grid)
        u95_null, _, _ = compute_mu_upper_limits_and_q0(d["null"], mu_grid)
        _, z_cal = calibrate_discovery_significance(q0_sm, q0_null)
        q = lambda a: [float(np.quantile(a, v)) for v in (0.16, 0.5, 0.84)]  # noqa: E731
        discovery[meth] = {
            "z0_cal_sm_median": q(z_cal)[1], "z0_cal_sm_16_84": [q(z_cal)[0], q(z_cal)[2]],
            "z0_raw_sm_median": float(np.median(z_raw_sm)),
            "q0_null_frac_zero": float(np.mean(q0_null <= 0.0)), "q0_sm_frac_zero": float(np.mean(q0_sm <= 0.0)),
            "q0_null_quantiles_16_50_84": q(q0_null), "q0_sm_quantiles_16_50_84": q(q0_sm),
            "mu95_sm_median": q(u95_sm)[1], "mu95_sm_16_84": [q(u95_sm)[0], q(u95_sm)[2]],
            "mu95_null_median": q(u95_null)[1], "mu95_null_16_84": [q(u95_null)[0], q(u95_null)[2]],
        }
        results[meth].update({k: v for k, v in discovery[meth].items()})
        discovery[meth]["_z_cal"] = z_cal

    # ---- Report -----------------------------------------------------------------------------------
    print(f"\n=== PAIRS vs binned classifier ({len(theta_prior)} prior sets; prior NLL {prior.prior_nll:.4f}) ===")
    for name, v in results.items():
        print(
            f"  {name:<24} NLL={v['test_nll']:.4f} RMAE(mu)={v['rmae_mu']:.4f} RMAE(kl)={v['rmae_kl']:.4f} "
            f"ACAUC2D={v['acauc_2d_hpd']:.4f} ACAUC(mu)={v['acauc_mu_marginal']:.4f} ACAUC(kl)={v['acauc_kl_marginal']:.4f}"
        )
    for meth in ("pairs", "binned_classifier"):
        v = results[meth]
        print(
            f"  {meth:<18} Z0cal(SM)={v['z0_cal_sm_median']:.2f} {v['z0_cal_sm_16_84']} | "
            f"mu95(SM)={v['mu95_sm_median']:.2f} {v['mu95_sm_16_84']} | mu95(null)={v['mu95_null_median']:.2f} {v['mu95_null_16_84']}"
        )

    out_dir = args.output_dir / "binned_classifier"
    (out_dir / "figs").mkdir(parents=True, exist_ok=True)
    results["_meta"] = {
        "classifier": clf_info, "n_bins_after_merge": binned.n_bins, "bin_edges": binned.bin_edges.tolist(), "mc_stat": mc_stat,
        "binned_nuisances": args.binned_nuisances, "n_prior_sets": int(len(theta_prior)),
        "n_null_sets": args.n_null_sets, "n_sm_sets": args.n_sm_sets,
        "grid": [args.n_mu_grid, args.n_kl_grid],
    }
    (out_dir / "comparison.json").write_text(json.dumps(results, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(pairs_res.alpha_grid, pairs_res.cov_2d_hpd, label="PAIRS")
    axes[0].plot(binned_res.alpha_grid, binned_res.cov_2d_hpd, label="Binned classifier")
    axes[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[0].set(xlabel="Credible level", ylabel="Empirical coverage (2D HPD)", title="Calibration")
    axes[0].legend()
    bins = np.linspace(-1, 5, 31)
    for meth, label in (("pairs", "PAIRS"), ("binned_classifier", "Binned classifier")):
        axes[1].hist(discovery[meth]["_z_cal"], bins=bins, histtype="step", label=label)
    axes[1].set(xlabel="Calibrated Z0 (SM, mu=1, kl=1)", ylabel="Datasets", title="Discovery significance")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "figs" / "pairs_vs_binned.png", dpi=150)
    plt.close(fig)
    print(f"Saved {out_dir / 'comparison.json'} and figs/pairs_vs_binned.png")


if __name__ == "__main__":
    main()
