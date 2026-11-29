"""Sweep the PAIRS embedding dimension l: train Stage 1 -> 2 -> 3 and evaluate for each (l, seed).

Purpose: find where the learned summary saturates (sufficiency needs l >= k, Theorem 1 /
Corollary 2 of arXiv:2605.07972) by comparing Stage 1/3 validation NLL, test NLL, RMAE and ACAUC.

Reads the CSV inputs in ``--data-dir`` (as for ``run_pipeline.py``). Uses the default prior and
the default ``TrainConfig`` (``stat_only`` nuisances, Stage 1 importance weighting on, Gaussian
Stage 3 base); only the options below are configurable. Each run is stored in
``<output-dir>/l<dim>_s<seed>/`` (checkpoints, stage2_cache).

Writes ``<output-dir>/embed_dim_scan.json`` (one row per (l, seed)) and
``<output-dir>/figs/embed_dim_scan.png`` (test NLL, mean RMAE, ACAUC vs l; mean with min/max
across seeds). ``--smoke`` overrides to l in {4, 8}, 1 seed and tiny training budgets.

Examples:
  uv run python scan_embed_dim.py --embed-dims 8 16 32 64 --seeds 123 124 --device mps
  uv run python scan_embed_dim.py --smoke
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pairs_bbtautau.config import (
    DEFAULT_INFERENCE_DIR,
    DataConfig,
    ModelConfig,
    PairsConfig,
    PriorConfig,
    TrainConfig,
    resolve_device,
    seed_everything,
)
from pairs_bbtautau.data import build_splits, load_or_build_process_cache
from pairs_bbtautau.metrics import evaluate_stage3_model
from pairs_bbtautau.models import PairsModel
from pairs_bbtautau.physics import UniformPrior2D
from pairs_bbtautau.stages import load_checkpoint, run_stage2, train_stage1, train_stage3


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--embed-dims", type=int, nargs="+", default=[2, 4, 8, 12, 16, 32, 64], help="Embedding dimensions l to scan.")
    p.add_argument("--seeds", type=int, nargs="+", default=[123], help="Seeds to run for each l (error bars show min/max across seeds).")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_INFERENCE_DIR, help="Directory with <process>.csv and .csv.meta files.")
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_INFERENCE_DIR / "cache", help="Selected-event .npz cache directory.")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_INFERENCE_DIR / "outputs" / "embed_scan", help="Directory for per-run subdirectories, embed_dim_scan.json and figs/.")
    p.add_argument("--lumi", type=float, default=100_000.0, help="Integrated luminosity in pb^-1.")
    p.add_argument("--k-factor", type=float, default=1.0, help="HH K-factor multiplier.")
    p.add_argument("--stage1-epochs", type=int, default=30, help="Stage 1 maximum epochs.")
    p.add_argument("--stage1-batches", type=int, default=150, help="Stage 1 batches per epoch.")
    p.add_argument("--stage2-train-sets", type=int, default=20_000, help="Cached Stage 2 training datasets.")
    p.add_argument("--stage2-val-sets", type=int, default=4_000, help="Cached Stage 2 validation datasets.")
    p.add_argument("--stage2-test-sets", type=int, default=2_000, help="Cached Stage 2 test datasets.")
    p.add_argument("--stage3-epochs", type=int, default=80, help="Stage 3 maximum epochs.")
    p.add_argument("--eval-samples", type=int, default=1000, help="Posterior samples per test dataset in evaluation.")
    p.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto", help="Torch device.")
    p.add_argument("--smoke", action="store_true", help="Tiny fast run (l in {4, 8}, one seed, minimal training).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.smoke:
        args.embed_dims = [4, 8]
        args.seeds = [123]
        args.stage1_epochs = 2
        args.stage1_batches = 4
        args.stage2_train_sets = 64
        args.stage2_val_sets = 32
        args.stage2_test_sets = 32
        args.stage3_epochs = 2
        args.eval_samples = 64

    device = resolve_device(args.device)
    data_cfg = DataConfig(
        data_dir=args.data_dir,
        cache_dir=args.cache_dir,
        lumi_pb_inv=args.lumi,
        hh_k_factor=args.k_factor,
    )
    processes = load_or_build_process_cache(data_cfg)
    splits, feature_stats = build_splits(processes, data_cfg)
    prior_cfg = PriorConfig()
    prior = UniformPrior2D(prior_cfg)

    results_list: list[dict[str, float | int]] = []
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "figs").mkdir(parents=True, exist_ok=True)

    for emb_dim in args.embed_dims:
        for seed in args.seeds:
            seed_everything(seed)
            run_dir = args.output_dir / f"l{emb_dim}_s{seed}"
            cfg = PairsConfig(
                prior=prior_cfg,
                data=data_cfg,
                model=ModelConfig(embed_dim=emb_dim),
                train=TrainConfig(
                    seed=seed,
                    device=args.device,
                    stage1_epochs=args.stage1_epochs,
                    stage1_batches_per_epoch=args.stage1_batches,
                    stage1_val_sets=128 if args.smoke else 8192,
                    stage2_n_train_sets=args.stage2_train_sets,
                    stage2_n_val_sets=args.stage2_val_sets,
                    stage2_n_test_sets=args.stage2_test_sets,
                    stage3_epochs=args.stage3_epochs,
                    eval_num_samples=args.eval_samples,
                ),
                output_dir=run_dir,
            )

            import torch
            sig_pool = splits["train_s1"].processes[splits["train_s1"].signal]
            model = PairsModel(
                jet_feat_dim=sig_pool.jet_features.shape[-1],
                evt_feat_dim=sig_pool.evt_features.shape[-1],
                theta_mean=torch.tensor(prior.mean, dtype=torch.float32),
                theta_std=torch.tensor(prior.std, dtype=torch.float32),
                cfg=cfg.model,
            )
            s1_hist = train_stage1(
                model=model,
                train_split=splits["train_s1"],
                val_split=splits["val"],
                prior=prior,
                feature_stats=feature_stats,
                cfg=cfg,
                device=device,
            )
            model_s1, _ = load_checkpoint(run_dir / "checkpoints" / "stage1_best.pt", cfg, prior, device)
            aggs = run_stage2(model=model_s1, splits=splits, prior=prior, cfg=cfg, device=device)
            s3_hist = train_stage3(
                model=model_s1,
                agg_train=aggs["train"],
                agg_val=aggs["val"],
                prior=prior,
                feature_stats=feature_stats,
                cfg=cfg,
                device=device,
            )
            model_s3, _ = load_checkpoint(run_dir / "checkpoints" / "stage3_best.pt", cfg, prior, device)
            eval_res = evaluate_stage3_model(
                model=model_s3,
                prior=prior,
                agg_test=aggs["test"],
                device=device,
                num_samples=args.eval_samples,
            )
            row = {
                "embed_dim": emb_dim,
                "seed": seed,
                "stage1_best_val_nll": float(min(s1_hist["val_nll"])),
                "stage3_best_val_nll": float(min(s3_hist["val_nll"])),
                "test_nll": float(eval_res.test_nll),
                "rmae_mu": float(eval_res.rmae_mu),
                "rmae_kl": float(eval_res.rmae_kl),
                "rmae_mean": float(eval_res.rmae_mean),
                "acauc_2d_hpd": float(eval_res.acauc_2d_hpd),
            }
            results_list.append(row)
            print(f"[l={emb_dim}, seed={seed}] Test NLL={row['test_nll']:.4f} | RMAE={row['rmae_mean']:.4f} | ACAUC={row['acauc_2d_hpd']:.4f}")

    (args.output_dir / "embed_dim_scan.json").write_text(json.dumps(results_list, indent=2) + "\n")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    dims = sorted({r["embed_dim"] for r in results_list})

    def _agg(key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per-dim mean and min/max across seeds."""
        vals = [np.array([r[key] for r in results_list if r["embed_dim"] == d]) for d in dims]
        mean = np.array([v.mean() for v in vals])
        lo = np.array([v.min() for v in vals])
        hi = np.array([v.max() for v in vals])
        return mean, mean - lo, hi - mean

    panels = [
        ("test_nll", "o-", None, "Test NLL (nats)", r"Test NLL vs $\ell$"),
        ("rmae_mean", "s-", "#d97724", "Mean RMAE", r"Mean RMAE vs $\ell$"),
        ("acauc_2d_hpd", "^-", "#2ca02c", "ACAUC (2D HPD)", r"Calibration vs $\ell$"),
    ]
    for ax, (key, fmt, color, ylabel, title) in zip(axes, panels):
        mean, err_lo, err_hi = _agg(key)
        ax.errorbar(dims, mean, yerr=[err_lo, err_hi], fmt=fmt, color=color, capsize=3)
        ax.set_xscale("log", base=2)
        ax.set_xlabel(r"Embedding dim $\ell$")
        ax.set_ylabel(ylabel)
        ax.set_title(title + " (mean, min/max over seeds)")

    fig.tight_layout()
    fig.savefig(args.output_dir / "figs" / "embed_dim_scan.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
