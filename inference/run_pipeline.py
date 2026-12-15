"""Train and evaluate the PAIRS posterior estimator for (mu_HH, kappa_lambda) on bb-tautau events.

Pipeline (``--stage`` picks exactly one step, or ``all`` = stage1 -> stage2 -> stage3 -> eval):

  prepare  Parse CSVs, apply selection, build the .npz cache and the 4-way disjoint split
           (train_s1/train_s3/val/test), print yields, write figs/yields_vs_kl; then exit.
  stage1   Train the per-event embedder + flow head on tiny sets N in {1, M}.
           Writes checkpoints/stage1_best.pt.
  stage2   Embed every MC event once with the frozen embedder and cache Poisson-drawn
           dataset aggregates (T_bar, N, theta). Needs stage1_best.pt; writes stage2_cache/.
  stage3   Fine-tune the flow head on the aggregates. Needs stage1_best.pt and the cached
           stage2_cache/agg_{train,val}.pt (so stage2 must have run). Trains on the cached
           agg_train.pt sets only; on-the-fly sampling from train_s3 needs ``--stage all``
           or ``--stage from_stage2``.
  eval     Metrics + plots. Needs checkpoints/stage3_best.pt and stage2_cache/agg_test.pt.
  from_stage2  stage2 -> stage3 -> eval in one process from an existing stage1_best.pt
           (Stage 3 uses on-the-fly aggregates, exactly as in ``all``).

Inputs: ``HH.csv top.csv DYbb.csv ZH.csv higgs.csv`` (+ ``<name>.csv.meta`` holding ``n_gen=``)
in ``--data-dir`` (default: ``inference/``), produced by ``rivet/``. Selected events are cached
in ``--cache-dir`` as ``bbtautau_2b2tau_maxjets<J>_lumi<L>.npz``; this cache is NOT invalidated when
a CSV changes, so delete it after regenerating inputs.

Outputs (under ``--output-dir``, default ``inference/outputs``):
  checkpoints/stage{1,3}_best.pt + checkpoints/config.json (read by the other scripts, so
  lumi / k-factor / embed-dim / nuisances need not be repeated), stage2_cache/
  (agg_{train,val,test,benchmarks}.pt), metrics.json
  (test NLL, MAE/RMAE, ACAUC), and figs/ (yields_vs_kl, stage{1,3}_loss, predicted_vs_true,
  calibration_acauc, posterior_sm, posterior_contours_grid).

Key modelling options:
  * Stage 1 sampling: ``--stage1-iw`` (default) uses an importance-weighted loss with a fixed
    50/50 bkg/HH proposal at the target prior (see WeightedPAIRS.md); ``--no-stage1-iw
    --stage1-mu-max 150`` instead draws mu_HH from a widened range so small sets contain signal.
    ``--stage1-clf-is`` adds a NominalClassifier-based defensive per-event importance sampler
    (see Importance.md). ``--stage1-m-max/--stage1-n2-frac`` set the second set size M and the
    fraction of sets using N=M.
  * Stage 3: Gaussian base by default; ``--stage3-uniform-base`` uses Uniform(-1,1)^2 (exact
    bounded support), ``--stage3-logit-mu`` a logit transform of mu_HH.
  * Nuisances: ``--nuisances {stat_only,norm,norm_shape}``. ``norm`` adds log-normal rate
    multipliers (top/DYbb/ZH sigma=``--bkg-norm-sigma``, higgs min(0.2, that), HH ``--hh-norm-sigma``);
    ``norm_shape`` adds JES/TES/JER shape nuisances.
  * ``--embed-dim`` is the embedding size l (code default 16; the production run uses 256).

Sanity checks after a run: figs/stage1_loss.png (val NLL clearly below the prior baseline, no
premature overfitting; run check_llr_embedding.py), figs/stage3_loss.png (val NLL below 5.011, the
uniform-prior NLL for the default prior, small train-val gap), metrics.json / figs/calibration_acauc.png
(ACAUC below ~0.03), figs/predicted_vs_true.png (bias, pulls), figs/posterior_*.png, and
run_benchmarks.py for the NLL gain over the rate-only baseline.

Examples:
  uv run python run_pipeline.py --stage all --device mps
  uv run python run_pipeline.py --stage stage3 --stage3-epochs 120 --output-dir outputs/run1
  # settled production command (about 25 min of Stage 1 on Apple MPS):
  uv run python run_pipeline.py --stage all \\
    --nuisances norm --k-factor 3.0 --embed-dim 256 \\
    --no-stage1-iw --stage1-mu-max 150 --stage1-clf-is \\
    --stage1-n2-frac 0.95 --stage1-epochs 60 --stage1-batches 200 --stage1-patience 25 \\
    --stage2-mc-bootstrap --device mps \\
    --output-dir outputs/norm_k3_l256_mu150_clf_is_n2_95
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch

from pairs_bbtautau.config import (
    DEFAULT_INFERENCE_DIR,
    DataConfig,
    ModelConfig,
    NuisanceConfig,
    PairsConfig,
    PriorConfig,
    TrainConfig,
    resolve_device,
    seed_everything,
)
from pairs_bbtautau.data import build_splits, load_or_build_process_cache
from pairs_bbtautau.metrics import evaluate_stage3_model
from pairs_bbtautau.models import PairsModel
from pairs_bbtautau.physics import (
    UniformPrior2D,
    build_nuisance_model,
    compute_hh_weights,
)
from pairs_bbtautau.plotting import (
    plot_calibration_acauc,
    plot_loss_curves,
    plot_posterior_contours,
    plot_predicted_vs_true,
    plot_yields_vs_kl,
)
from pairs_bbtautau.stages import load_checkpoint, run_stage2, train_stage1, train_stage3


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--stage",
        choices=["all", "prepare", "stage1", "stage2", "stage3", "eval", "from_stage2"],
        default="all",
        help="Pipeline stage(s) to execute. 'from_stage2' reuses checkpoints/stage1_best.pt and runs Stage 2, Stage 3 (with on-the-fly aggregates, as in 'all') and eval in one process.",
    )
    p.add_argument("--data-dir", type=Path, default=DEFAULT_INFERENCE_DIR, help="Directory with <process>.csv and .csv.meta files.")
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_INFERENCE_DIR / "cache", help="Directory for the selected-event .npz cache.")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_INFERENCE_DIR / "outputs", help="Run directory for checkpoints, stage2_cache, metrics.json and figs.")
    p.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto", help="Torch device.")
    p.add_argument("--seed", type=int, default=123, help="Global RNG seed.")
    p.add_argument("--config-json", type=Path, default=None,
                   help="Start from a saved config.json (e.g. outputs/mu15_lr3/checkpoints/config.json) instead of the other "
                        "flags; only --seed, --split-seed, --device and --output-dir are then applied on top (replicates).")
    p.add_argument("--split-seed", type=int, default=None, help="With --config-json: override data.split_seed (MC pool split).")
    p.add_argument("--override", action="append", default=[], metavar="SECTION.FIELD=JSON",
                   help="With --config-json: set a config field, e.g. prior.kl_min=0.99 or nuisance.mode='\"stat_only\"' (repeatable; ablations).")

    # Physics & Prior bounds
    p.add_argument("--lumi", type=float, default=100_000.0, help="Integrated luminosity in pb^-1.")
    p.add_argument("--k-factor", type=float, default=1.0, help="NNLO/LO K-factor multiplier on HH signal.")
    p.add_argument("--max-jets", type=int, default=12, help="Jets kept per event (pad/truncate).")
    p.add_argument("--mu-min", type=float, default=0.0, help="Prior lower bound on mu_HH.")
    p.add_argument("--mu-max", type=float, default=10.0, help="Prior upper bound on mu_HH.")
    p.add_argument("--kl-min", type=float, default=-5.0, help="Prior lower bound on kappa_lambda.")
    p.add_argument("--kl-max", type=float, default=10.0, help="Prior upper bound on kappa_lambda.")

    # Model architecture
    p.add_argument("--embed-dim", type=int, default=16, help="Per-event embedding dimension l.")
    p.add_argument("--flow-transforms", type=int, default=4, help="Number of coupling layers in the flow head.")
    p.add_argument("--flow-hidden-dim", type=int, default=64, help="Hidden width of flow conditioner and context network.")
    p.add_argument("--flow-bins", type=int, default=10, help="Rational-quadratic spline bins per coupling layer.")

    # Stage 1 hyperparameters
    p.add_argument("--stage1-epochs", type=int, default=30, help="Stage 1 maximum epochs.")
    p.add_argument("--stage1-batches", type=int, default=150, help="Stage 1 batches per epoch.")
    p.add_argument("--stage1-batch-size", type=int, default=512, help="Stage 1 sets per batch.")
    p.add_argument("--stage1-val-sets", type=int, default=8192, help="Number of fixed Stage 1 validation sets.")
    p.add_argument("--stage1-lr", type=float, default=5e-4, help="Stage 1 peak learning rate (AdamW, warmup + cosine).")
    p.add_argument("--stage1-patience", type=int, default=10, help="Stage 1 early-stopping patience (epochs).")
    p.add_argument(
        "--stage1-mu-max",
        type=float,
        default=0.0,
        help="Upper mu_HH bound for Stage 1 N in {1,M} pretraining; <=0 matches target prior.",
    )
    p.add_argument(
        "--stage1-m-max",
        type=int,
        default=2,
        help="Second cardinality M >= 2 for Stage 1 N in {1, M} pretraining (Corollary 3).",
    )
    p.add_argument(
        "--stage1-n2-frac",
        type=float,
        default=0.5,
        help="Fraction of Stage 1 sets drawn with cardinality N=M (default 0.5).",
    )
    p.add_argument(
        "--stage1-iw",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use importance-weighted Stage 1 loss with fixed 50/50 bkg/HH proposal q_0.",
    )
    p.add_argument(
        "--stage1-clf-is",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use a NominalClassifier surrogate as a defensive per-event importance sampler in Stage 1.",
    )
    p.add_argument(
        "--stage1-reference-is",
        type=str,
        default=None,
        help="Path to a reference_ratio.pt ensemble: Stage 1 per-event importance sampling with its p_s/p_b "
        "(kl and rate priors). The ensemble's detector response must match --detector-smearing.",
    )
    p.add_argument("--stage1-is-score", choices=["ratio", "posterior"], default="ratio",
                   help="Importance score: p_s/p_b (ratio) or p_s/(p_s+p_b) (posterior).")
    p.add_argument("--stage1-is-mix", type=float, default=0.5,
                   help="Fraction of the Stage 1 per-event proposal drawn from the score-tilted density (rest nominal).")
    p.add_argument("--stage1-is-mode", choices=["within", "split", "thin"], default="within",
                   help="'within': tilt each process within itself (process shares at the true yields); 'split': per slot "
                        "(1-a) nominal + a/2 untilted HH + a/2 background tilted by the score across all backgrounds; "
                        "'thin': unweighted draws from the thinned model lambda*pi, pi = (1+r)/(1+r/r_sat), r = p_s/p_b.")
    p.add_argument("--stage1-thin-mu0", type=float, default=1.0,
                   help="Thin mode: pi saturates where s/b = 1 at this mu (kl = 1).")
    p.add_argument("--detector-smearing", action="store_true",
                   help="Smear every event once with the fixed features.DetectorResponse before splitting.")

    # Stage 2 caching
    p.add_argument("--stage2-train-sets", type=int, default=20_000, help="Cached Stage 2 training datasets.")
    p.add_argument("--stage2-val-sets", type=int, default=4_000, help="Cached Stage 2 validation datasets.")
    p.add_argument("--stage2-test-sets", type=int, default=2_000, help="Cached Stage 2 test datasets.")
    p.add_argument(
        "--stage2-mc-bootstrap",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Bootstrap Stage 2 train MC weights via m_i ~ Poisson(1) (exact MC-stat marginalization).",
    )

    # Stage 3 hyperparameters
    p.add_argument("--stage3-epochs", type=int, default=80, help="Stage 3 maximum epochs.")
    p.add_argument("--stage3-batch-size", type=int, default=256, help="Stage 3 datasets per batch.")
    p.add_argument("--stage3-lr", type=float, default=4e-4, help="Stage 3 peak learning rate.")
    p.add_argument(
        "--stage3-mu-tilt-frac",
        type=float,
        default=0.0,
        help="Train Stage 3 under a prior tilted towards low mu_HH: weight of the exponential component "
        "(0 = uniform target prior). The tilt is divided back out at inference, so posteriors, q0 and limits "
        "refer to the uniform target prior.",
    )
    p.add_argument("--stage3-mu-tilt-scale", type=float, default=1.5, help="Scale of the low-mu_HH exponential tilt.")
    p.add_argument("--stage3-patience", type=int, default=15, help="Stage 3 early-stopping patience (epochs).")
    p.add_argument(
        "--no-stage3-reinit-head",
        action="store_true",
        help="Keep the Stage 1 flow head weights instead of re-initialising the head for Stage 3.",
    )
    p.add_argument(
        "--stage3-logit-mu",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use logit transform on mu_HH in Stage 3 flow head to eliminate [0, mu_max] boundary leakage.",
    )
    p.add_argument(
        "--stage3-uniform-base",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use Uniform(-1, 1)^2 base with tail_bound=1.0 in Stage 3 flow head for exact bounded support.",
    )

    # Nuisance parameters
    p.add_argument(
        "--nuisances",
        choices=["stat_only", "norm", "norm_shape"],
        default="stat_only",
        help="Set-level nuisance mode: stat_only, norm, or norm_shape (norm + JES/TES/JER).",
    )
    p.add_argument("--bkg-norm-sigma", type=float, default=0.50, help="Log-normal sigma for top/DYbb/ZH.")
    p.add_argument("--hh-norm-sigma", type=float, default=0.06, help="Log-normal sigma for HH (LHCHWG ~6%%).")
    p.add_argument("--jes-sigma", type=float, default=0.03, help="Jet energy scale log-normal sigma.")
    p.add_argument("--tes-sigma", type=float, default=0.03, help="Tau energy scale log-normal sigma.")
    p.add_argument("--jer-sigma", type=float, default=0.05, help="Jet energy resolution smearing scale.")

    # Evaluation
    p.add_argument("--eval-samples", type=int, default=1000, help="Posterior samples per test dataset in evaluation.")
    return p.parse_args()


def build_config(args: argparse.Namespace) -> PairsConfig:
    if args.config_json is not None:
        cfg = PairsConfig.load_json(args.config_json)
        cfg.train.seed = args.seed
        cfg.train.device = args.device
        cfg.output_dir = args.output_dir
        if args.split_seed is not None:
            cfg.data.split_seed = args.split_seed
        for item in args.override:
            key, val = item.split("=", 1)
            sec, fld = key.split(".", 1)
            target = getattr(cfg, sec)
            if not hasattr(target, fld):
                raise SystemExit(f"--override: unknown field {key}")
            setattr(target, fld, json.loads(val))
        cfg.validate()
        return cfg
    s1_mu_max = None if args.stage1_mu_max <= 0 else float(args.stage1_mu_max)
    cfg = PairsConfig(
        prior=PriorConfig(
            mu_min=args.mu_min,
            mu_max=args.mu_max,
            kl_min=args.kl_min,
            kl_max=args.kl_max,
        ),
        data=DataConfig(
            data_dir=args.data_dir,
            cache_dir=args.cache_dir,
            lumi_pb_inv=args.lumi,
            hh_k_factor=args.k_factor,
            max_jets=args.max_jets,
            detector_smearing=args.detector_smearing,
        ),
        model=ModelConfig(
            embed_dim=args.embed_dim,
            flow_num_transforms=args.flow_transforms,
            flow_hidden_dim=args.flow_hidden_dim,
            flow_num_bins=args.flow_bins,
            context_hidden_dim=args.flow_hidden_dim,
        ),
        train=TrainConfig(
            seed=args.seed,
            device=args.device,
            stage1_epochs=args.stage1_epochs,
            stage1_batches_per_epoch=args.stage1_batches,
            stage1_batch_size=args.stage1_batch_size,
            stage1_val_sets=args.stage1_val_sets,
            stage1_lr=args.stage1_lr,
            stage1_patience=args.stage1_patience,
            stage1_mu_max=s1_mu_max,
            stage1_m_max=args.stage1_m_max,
            stage1_n2_frac=args.stage1_n2_frac,
            stage1_importance_weighted=args.stage1_iw,
            stage1_clf_is=args.stage1_clf_is,
            stage1_reference_is=args.stage1_reference_is,
            stage1_is_score=args.stage1_is_score,
            stage1_is_mix=args.stage1_is_mix,
            stage1_is_mode=args.stage1_is_mode,
            stage1_thin_mu0=args.stage1_thin_mu0,
            stage2_n_train_sets=args.stage2_train_sets,
            stage2_n_val_sets=args.stage2_val_sets,
            stage2_n_test_sets=args.stage2_test_sets,
            stage2_mc_bootstrap=args.stage2_mc_bootstrap,
            stage3_epochs=args.stage3_epochs,
            stage3_batch_size=args.stage3_batch_size,
            stage3_lr=args.stage3_lr,
            stage3_patience=args.stage3_patience,
            stage3_reinit_head=not args.no_stage3_reinit_head,
            stage3_logit_mu=args.stage3_logit_mu,
            stage3_uniform_base=args.stage3_uniform_base,
            stage3_mu_tilt_frac=args.stage3_mu_tilt_frac,
            stage3_mu_tilt_scale=args.stage3_mu_tilt_scale,
            eval_num_samples=args.eval_samples,
        ),
        nuisance=NuisanceConfig(
            mode=args.nuisances,
            log_sigmas={
                "top": args.bkg_norm_sigma,
                "DYbb": args.bkg_norm_sigma,
                "ZH": args.bkg_norm_sigma,
                "higgs": min(0.20, args.bkg_norm_sigma),
                "HH": args.hh_norm_sigma,
            },
            jes_sigma=args.jes_sigma,
            tes_sigma=args.tes_sigma,
            jer_sigma=args.jer_sigma,
        ),
        output_dir=args.output_dir,
    )
    cfg.validate()
    return cfg


def print_process_summary(processes: dict, splits: dict) -> None:
    print("\n=== Dataset & Yield Summary (stat-only, 100 fb^-1 default) ===")
    total_bkg = 0.0
    for name, proc in processes.items():
        y_nom = float(proc.weights[:, 0].sum())
        if name != "HH":
            total_bkg += y_nom
        s1_n = splits["train_s1"].processes[name].num_events
        s3_n = splits["train_s3"].processes[name].num_events
        va_n = splits["val"].processes[name].num_events
        te_n = splits["test"].processes[name].num_events
        print(
            f"  {name:5s} | n_gen={proc.n_gen:7,d} | selected={proc.num_events:6,d} "
            f"(s1/s3/va/te={s1_n}/{s3_n}/{va_n}/{te_n}) | yield_nom={y_nom:9.3f}"
        )
    print(f"  Total SM background expected yield: {total_bkg:.3f}")
    hh = processes["HH"]
    for kl in (-5.0, -4.0, 0.0, 1.0, 2.0, 5.0, 10.0):
        y_kl = float(compute_hh_weights(hh.weights, 1.0, kl).sum())
        print(f"  HH expected yield (mu_HH=1, kl={kl:5.1f}): {y_kl:8.3f}")
    print()


def main() -> None:
    args = parse_args()
    cfg = build_config(args)
    seed_everything(cfg.train.seed)
    device = resolve_device(cfg.train.device)
    print(f"Using device: {device}")

    t0 = time.time()
    processes = load_or_build_process_cache(cfg.data)
    splits, feature_stats = build_splits(processes, cfg.data)
    print(f"Loaded & split selected events in {time.time() - t0:.2f}s")
    print_process_summary(processes, splits)

    prior = UniformPrior2D(cfg.prior)
    nuisance_model = build_nuisance_model(cfg.nuisance)
    print(f"Nuisance mode: {cfg.nuisance.mode}" + (f" ({cfg.nuisance.log_sigmas})" if cfg.nuisance.mode != "stat_only" else ""))
    fig_dir = cfg.output_dir / "figs"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_yields_vs_kl(
        processes, cfg.prior, fig_dir, hh_k_factor=cfg.data.hh_k_factor, lumi_pb_inv=cfg.data.lumi_pb_inv
    )

    if args.stage == "prepare":
        return

    jet_feat_dim, evt_feat_dim = feature_stats.jet_dim, feature_stats.evt_dim

    hist_s1 = None
    hist_s3 = None
    ckpt_s1 = cfg.output_dir / "checkpoints" / "stage1_best.pt"
    ckpt_s3 = cfg.output_dir / "checkpoints" / "stage3_best.pt"
    cache_dir = cfg.output_dir / "stage2_cache"

    if args.stage in ("all", "stage1"):
        theta_mean = torch.tensor(prior.mean, dtype=torch.float32, device=device)
        theta_std = torch.tensor(prior.std, dtype=torch.float32, device=device)
        model = PairsModel(
            jet_feat_dim=jet_feat_dim,
            evt_feat_dim=evt_feat_dim,
            theta_mean=theta_mean,
            theta_std=theta_std,
            cfg=cfg.model,
        ).to(device)
        t_s1 = time.time()
        hist_s1 = train_stage1(
            model=model,
            train_split=splits["train_s1"],
            val_split=splits["val"],
            prior=prior,
            feature_stats=feature_stats,
            cfg=cfg,
            device=device,
            nuisance_model=nuisance_model,
        )
        print(f"Stage 1 finished in {time.time() - t_s1:.1f}s")
    else:
        if args.stage == "eval":
            if not ckpt_s3.exists():
                raise FileNotFoundError(
                    f"--stage eval requires a trained Stage 3 checkpoint, but {ckpt_s3} does not exist. "
                    "Run --stage stage3 (or --stage all) first."
                )
            ckpt_to_load = ckpt_s3
        else:
            ckpt_to_load = ckpt_s1
        model, extra = load_checkpoint(ckpt_to_load, cfg, prior, device)
        if extra.get("stage") == 1:
            hist_s1 = extra.get("history")
        elif args.stage == "eval":
            hist_s3 = extra.get("history")
            if ckpt_s1.exists():
                hist_s1 = torch.load(ckpt_s1, map_location="cpu", weights_only=False).get("extra", {}).get("history")

    aggregates = None
    if args.stage in ("all", "stage2", "from_stage2"):
        t_s2 = time.time()
        aggregates = run_stage2(
            model=model,
            splits=splits,
            prior=prior,
            cfg=cfg,
            device=device,
            nuisance_model=nuisance_model,
            feature_stats=feature_stats,
        )
        print(f"Stage 2 finished in {time.time() - t_s2:.1f}s")

    if args.stage in ("all", "stage3", "from_stage2"):
        if aggregates is None:
            agg_train = torch.load(cache_dir / "agg_train.pt", map_location="cpu", weights_only=False)
            agg_val = torch.load(cache_dir / "agg_val.pt", map_location="cpu", weights_only=False)
        else:
            agg_train = aggregates["train"]
            agg_val = aggregates["val"]

        train_agg_sampler = aggregates.get("_train_agg_sampler") if aggregates is not None else None
        t_s3 = time.time()
        hist_s3 = train_stage3(
            model=model,
            agg_train=agg_train,
            agg_val=agg_val,
            prior=prior,
            feature_stats=feature_stats,
            cfg=cfg,
            device=device,
            train_agg_sampler=train_agg_sampler,
        )
        print(f"Stage 3 finished in {time.time() - t_s3:.1f}s")

    if args.stage in ("all", "eval", "from_stage2"):
        if aggregates is None:
            agg_test = torch.load(cache_dir / "agg_test.pt", map_location="cpu", weights_only=False)
            bench_path = cache_dir / "agg_benchmarks.pt"
            bench_agg = torch.load(bench_path, map_location="cpu", weights_only=False) if bench_path.exists() else None
        else:
            agg_test = aggregates["test"]
            bench_agg = aggregates.get("benchmarks")

        t_ev = time.time()
        eval_res = evaluate_stage3_model(
            model=model,
            prior=prior,
            agg_test=agg_test,
            device=device,
            num_samples=cfg.train.eval_num_samples,
            num_acauc_levels=cfg.train.eval_acauc_levels,
        )
        print(f"\n=== Evaluation Results (elapsed {time.time() - t_ev:.1f}s) ===")
        print(f"  Test NLL (phys):   {eval_res.test_nll:.4f} (Prior baseline: {eval_res.prior_nll:.4f})")
        print(f"  MAE (mu_HH):       {eval_res.mae_mu:.4f}  | RMAE (mu_HH): {eval_res.rmae_mu:.4f}")
        print(f"  MAE (kappa_lam):   {eval_res.mae_kl:.4f}  | RMAE (kl):    {eval_res.rmae_kl:.4f}")
        print(f"  Mean RMAE:         {eval_res.rmae_mean:.4f}")
        print(f"  ACAUC (2D HPD):    {eval_res.acauc_2d_hpd:.4f}")
        print(f"  ACAUC (mu marg):   {eval_res.acauc_mu_marginal:.4f}")
        print(f"  ACAUC (kl marg):   {eval_res.acauc_kl_marginal:.4f}")

        metrics_summary = {
            "test_nll": eval_res.test_nll,
            "prior_nll": eval_res.prior_nll,
            "mae_mu": eval_res.mae_mu,
            "mae_kl": eval_res.mae_kl,
            "rmae_mu": eval_res.rmae_mu,
            "rmae_kl": eval_res.rmae_kl,
            "rmae_mean": eval_res.rmae_mean,
            "acauc_2d_hpd": eval_res.acauc_2d_hpd,
            "acauc_mu_marginal": eval_res.acauc_mu_marginal,
            "acauc_kl_marginal": eval_res.acauc_kl_marginal,
        }
        (cfg.output_dir / "metrics.json").write_text(json.dumps(metrics_summary, indent=2))

        plot_loss_curves(hist_s1, hist_s3, prior.prior_nll, fig_dir)
        plot_predicted_vs_true(eval_res, cfg.prior, fig_dir)
        plot_calibration_acauc(eval_res, fig_dir)
        if bench_agg is not None and cfg.model.theta_dims == 2:
            plot_posterior_contours(model, bench_agg, cfg.prior, device, fig_dir)
        print(f"Saved diagnostic plots to {fig_dir}")


if __name__ == "__main__":
    main()
