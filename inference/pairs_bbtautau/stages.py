"""The three PAIRS training stages plus checkpoint I/O.

* ``train_stage1``: jointly train the per-event embedder t_omega and the flow head on tiny sets
  (N in {1, M}, mean-pooled), optionally with importance weights / per-event importance sampling.
  Writes ``<output_dir>/checkpoints/stage1_best.pt`` (best validation NLL, early stopping) and
  ``stage1_last.pt`` (final epoch).
* ``run_stage2``: freeze t_omega, embed every MC event once and cache Poisson-drawn dataset
  aggregates (theta, T_bar, N, N_hh) for train (from ``train_s3``), val and test, plus a few fixed
  benchmark points. Writes ``<output_dir>/stage2_cache/``.
* ``train_stage3``: re-initialise (by default) and train the flow head on (T_bar, N) with t_omega
  frozen, either from the cached train aggregates or on the fly from a
  ``VectorizedAggregateSampler``. Writes ``checkpoints/stage3_best.pt``.
* ``save_checkpoint`` / ``load_checkpoint``: model weights + feature statistics, with
  ``config.json`` written next to the checkpoint so downstream scripts can rebuild the config.

All stages take a ``PairsConfig`` (see ``config.py``); the LR schedule is linear warmup followed
by cosine decay (``_build_warmup_cosine_scheduler``).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from .benchmarks import NominalClassifierImportanceSampler
from .config import PairsConfig, PriorConfig
from .data import FeatureStats, SplitDataset
from .models import PairsModel
from .physics import (
    EventImportanceSampler,
    NuisanceModel,
    ProcessSampler,
    StatOnlyNuisanceModel,
    TiltedMuPrior,
    UniformPrior2D,
    VectorizedAggregateSampler,
    EventSource,
)


def _build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_frac: float,
    min_lr_ratio: float = 0.01,
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup_steps = max(1, int(round(warmup_frac * total_steps)))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def save_checkpoint(
    path: Path,
    model: PairsModel,
    cfg: PairsConfig,
    feature_stats: FeatureStats,
    extra: dict[str, Any] | None = None,
) -> None:
    """Save ``model`` + ``feature_stats`` (+ free-form ``extra``, e.g. stage/history) to ``path``.

    Also writes ``cfg`` as ``config.json`` in the same directory (overwritten by every save).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "n_encoding_mode": model.n_encoding_mode,
        "stage1_n_max": model.stage1_n_max,
        "jet_feat_dim": model.jet_feat_dim,
        "evt_feat_dim": model.evt_feat_dim,
        "uniform_base": bool(getattr(model.flow_head, "uniform_base", False)),
        "feature_stats": feature_stats.to_dict(),
        "extra": extra or {},
    }
    torch.save(payload, path)
    cfg.save_json(path.parent / "config.json")


def load_checkpoint(
    path: Path,
    cfg: PairsConfig,
    prior: UniformPrior2D,
    device: torch.device,
) -> tuple[PairsModel, dict[str, Any]]:
    """Rebuild a ``PairsModel`` from ``path`` using ``cfg.model`` and the prior's theta moments.

    Restores the N-encoding mode and uniform-base flag stored in the checkpoint, loads weights
    non-strictly (prints a warning for missing/unexpected keys) and returns ``(model, extra)``
    where ``extra`` is the dict given to ``save_checkpoint`` (``stage``, ``best_epoch``, ``history``).
    """
    ckpt = torch.load(path, map_location=device, weights_only=False)
    theta_mean = torch.tensor(prior.mean, dtype=torch.float32, device=device)
    theta_std = torch.tensor(prior.std, dtype=torch.float32, device=device)
    model = PairsModel(
        jet_feat_dim=int(ckpt["jet_feat_dim"]),
        evt_feat_dim=int(ckpt["evt_feat_dim"]),
        theta_mean=theta_mean,
        theta_std=theta_std,
        cfg=cfg.model,
    ).to(device)
    model.n_encoding_mode = ckpt["n_encoding_mode"]
    model.stage1_n_max = float(ckpt["stage1_n_max"])
    if bool(ckpt.get("uniform_base", False)):
        model.reset_flow_head(uniform_base=True)
    missing, unexpected = model.load_state_dict(ckpt["model_state_dict"], strict=False)
    missing = [k for k in missing if k != "mu_tilt"]  # pre-tilt checkpoints: untilted default is correct
    if missing or unexpected:
        print(f"[load_checkpoint][WARNING] {path}: missing keys={list(missing)}, unexpected keys={list(unexpected)}")
    return model, ckpt.get("extra", {})


@torch.no_grad()
def _eval_stage1_val(
    model: PairsModel,
    val_theta: torch.Tensor,
    val_jets: torch.Tensor,
    val_jmask: torch.Tensor,
    val_evts: torch.Tensor,
    val_emask: torch.Tensor,
    device: torch.device,
    batch_size: int = 1024,
) -> float:
    model.eval()
    total_nll = 0.0
    n_total = int(val_theta.shape[0])
    for start in range(0, n_total, batch_size):
        end = min(start + batch_size, n_total)
        th = val_theta[start:end].to(device)
        jf = val_jets[start:end].to(device)
        jm = val_jmask[start:end].to(device)
        ef = val_evts[start:end].to(device)
        em = val_emask[start:end].to(device)
        nll = model.nll_from_sets(th, jf, jm, ef, em)
        total_nll += float(nll.sum().item())
    return total_nll / float(n_total)


def train_stage1(
    model: PairsModel,
    train_split: SplitDataset,
    val_split: SplitDataset,
    prior: UniformPrior2D,
    feature_stats: FeatureStats,
    cfg: PairsConfig,
    device: torch.device,
    nuisance_model: NuisanceModel | None = None,
    importance_sampler: EventImportanceSampler | None = None,
) -> dict[str, Any]:
    """Stage 1: jointly pretrain the per-event embedder t_omega and the flow head on sets with N in {1, M}.

    Sets are drawn by ``ProcessSampler`` from ``train_split`` with theta ~ the prior (or a prior with
    mu_max widened to ``train.stage1_mu_max``) and psi ~ ``nuisance_model``; a fraction
    ``stage1_n2_frac`` has N = M = ``stage1_m_max``, the rest N = 1. The loss is the NLL of
    theta (standardised, physical-unit Jacobian included), importance-weighted when
    ``stage1_importance_weighted`` or when per-event importance scores are active. Early stopping
    uses fixed validation sets built from ``val_split``.

    If ``importance_sampler`` is None, ``stage1_reference_is`` (a saved reference ratio ensemble,
    ``ReferenceRatioImportanceSampler``) or ``stage1_clf_is`` (a ``NominalClassifierImportanceSampler``
    fitted first) provide the per-event scores; ``stage1_is_mix`` sets the tilted fraction. The best checkpoint is saved to
    ``cfg.output_dir/checkpoints/stage1_best.pt`` and loaded back into ``model``.
    Returns the history dict (epoch, train_nll, val_nll, lr, prior_nll).
    """
    nuis = nuisance_model or StatOnlyNuisanceModel()
    tcfg = cfg.train
    if tcfg.stage1_clf_is and tcfg.stage1_reference_is:
        raise ValueError("stage1_clf_is and stage1_reference_is are mutually exclusive")
    if importance_sampler is None and tcfg.stage1_reference_is:
        from .reference_ratio import ReferenceRatioImportanceSampler

        importance_sampler = ReferenceRatioImportanceSampler.load(
            Path(tcfg.stage1_reference_is), device, score=tcfg.stage1_is_score
        )
    if importance_sampler is None and tcfg.stage1_clf_is:
        importance_sampler = NominalClassifierImportanceSampler.fit(
            train_split=train_split,
            val_split=val_split,
            cfg=cfg.model,
            device=device,
            hh_k_factor=cfg.data.hh_k_factor,
            seed=tcfg.seed,
            augment=tcfg.augment,
        )
    thin = tcfg.stage1_is_mode == "thin"
    if thin and importance_sampler is None:
        raise ValueError("stage1_is_mode='thin' needs stage1_reference_is (or an importance_sampler)")
    if thin and getattr(importance_sampler, "score", None) != "ratio":
        raise ValueError("stage1_is_mode='thin' needs the p_s/p_b ('ratio') score")
    event_scores = importance_sampler.score_split(train_split) if importance_sampler is not None else None
    train_sampler = ProcessSampler(
        train_split,
        nuis,
        hh_k_factor=cfg.data.hh_k_factor,
        feature_stats=feature_stats,
        event_scores=event_scores,
        augment=tcfg.augment,
        is_mix=tcfg.stage1_is_mix,
        is_mode=tcfg.stage1_is_mode,
        thin_mu0=tcfg.stage1_thin_mu0,
    )
    if event_scores is not None:
        for proc, row in train_sampler.proposal_summary().items():
            print(f"[stage1 IS] {proc:6s} " + "  ".join(f"{k}={v:.4g}" for k, v in row.items()), flush=True)
        if thin:
            print(f"[stage1 IS] mode=thin mu0={tcfg.stage1_thin_mu0} r_sat={train_sampler.thin_r_sat:.4g} unweighted; "
                  "validation sets drawn from the same thinned model", flush=True)
        else:
            print(f"[stage1 IS] mode={tcfg.stage1_is_mode} mix={tcfg.stage1_is_mix} weight bound {1.0 / (1.0 - tcfg.stage1_is_mix):.3g}", flush=True)
    # Thin mode: the thinned model is the Stage 1 model, so validation sets come from it too.
    val_sampler = ProcessSampler(
        val_split,
        nuis,
        hh_k_factor=cfg.data.hh_k_factor,
        feature_stats=feature_stats,
        event_scores=importance_sampler.score_split(val_split) if thin else None,
        is_mode="thin" if thin else "within",
        thin_mu0=tcfg.stage1_thin_mu0,
    )
    m_max = max(2, int(tcfg.stage1_m_max))
    model.to(device)
    model.configure_stage1(n_max=float(m_max))

    n2_frac = float(tcfg.stage1_n2_frac)
    if not (0.0 <= n2_frac <= 1.0):
        raise ValueError(f"stage1_n2_frac must be in [0, 1], got {n2_frac}")

    def _sample_sizes(n: int, rng: np.random.Generator) -> np.ndarray:
        return np.where(rng.uniform(0.0, 1.0, size=n) < n2_frac, m_max, 1)

    rng_train = np.random.default_rng(tcfg.seed + 101)
    rng_val = np.random.default_rng(tcfg.seed + 202)
    mu_max_s1 = tcfg.stage1_mu_max
    prior_s1 = prior
    if mu_max_s1 is not None:
        prior_s1 = UniformPrior2D(
            PriorConfig(
                mu_min=prior.cfg.mu_min,
                mu_max=float(mu_max_s1),
                kl_min=prior.cfg.kl_min,
                kl_max=prior.cfg.kl_max,
            )
        )
    model.set_theta_stats(
        torch.tensor(prior_s1.mean, dtype=torch.float32),
        torch.tensor(prior_s1.std, dtype=torch.float32),
    )

    # Pre-generate fixed validation sets at N in {1, M} for deterministic early stopping
    val_n_sets = tcfg.stage1_val_sets
    val_theta_np = prior_s1.sample(val_n_sets, rng_val)
    val_sizes = _sample_sizes(val_n_sets, rng_val)
    val_psi = nuis.sample_prior(val_n_sets, rng_val)
    val_jf, val_jm, val_ef = val_sampler.sample_small_sets_batch(
        val_theta_np, val_sizes, rng_val, psi=val_psi
    )
    val_emask = torch.arange(m_max)[None, :] < torch.from_numpy(val_sizes)[:, None]
    val_theta = torch.from_numpy(val_theta_np)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=tcfg.stage1_lr,
        weight_decay=tcfg.stage1_weight_decay,
    )
    total_steps = tcfg.stage1_epochs * tcfg.stage1_batches_per_epoch
    scheduler = _build_warmup_cosine_scheduler(optimizer, total_steps, tcfg.stage1_warmup_frac)

    history: dict[str, Any] = {
        "epoch": [],
        "train_nll": [],
        "val_nll": [],
        "lr": [],
        "prior_nll": float(prior_s1.prior_nll),
    }
    best_val_nll = float("inf")
    best_epoch = -1
    no_improve = 0
    ckpt_path = cfg.output_dir / "checkpoints" / "stage1_best.pt"

    for epoch in range(1, tcfg.stage1_epochs + 1):
        model.train()
        running_loss = 0.0
        pbar = tqdm(
            range(tcfg.stage1_batches_per_epoch),
            desc=f"Stage 1 Epoch {epoch:02d}/{tcfg.stage1_epochs}",
            leave=False,
        )
        for batch_idx in pbar:
            theta_np = prior_s1.sample(tcfg.stage1_batch_size, rng_train)
            sizes = _sample_sizes(tcfg.stage1_batch_size, rng_train)
            psi = nuis.sample_prior(tcfg.stage1_batch_size, rng_train)
            if tcfg.stage1_importance_weighted:
                jf, jm, ef, iw = train_sampler.sample_small_sets_importance_weighted(
                    theta_np, sizes, rng_train, psi=psi
                )
                iw_t = iw.to(device, non_blocking=True)
            elif event_scores is not None:
                jf, jm, ef, iw = train_sampler.sample_small_sets_batch(
                    theta_np, sizes, rng_train, psi=psi, return_is_weights=True
                )
                iw_t = iw.to(device, non_blocking=True)
            else:
                jf, jm, ef = train_sampler.sample_small_sets_batch(theta_np, sizes, rng_train, psi=psi)
                iw_t = None
            em = torch.arange(m_max)[None, :] < torch.from_numpy(sizes)[:, None]

            # Asynchronous host->device copies (pageable memory: values are staged at call time, so this is
            # exact). The host tensors stay referenced (jf, jm, ef, em, theta_np, iw) until the next
            # iteration, after ``loss.item()`` has synchronised the step.
            th_t = torch.from_numpy(theta_np).to(device, non_blocking=True)
            jf_d = jf.to(device, non_blocking=True)
            jm_d = jm.to(device, non_blocking=True)
            ef_d = ef.to(device, non_blocking=True)
            em_d = em.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            t_bar, counts = model.aggregate_sets(jf_d, jm_d, ef_d, em_d)
            nll_vec = model.nll_from_aggregates(th_t, t_bar, counts)
            loss = (iw_t * nll_vec).mean() if iw_t is not None else nll_vec.mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=tcfg.stage1_grad_clip)
            optimizer.step()
            scheduler.step()

            loss_val = float(loss.item())
            running_loss += loss_val
            pbar.set_postfix(nll=f"{loss_val:.4f}")

        train_nll = running_loss / float(tcfg.stage1_batches_per_epoch)
        val_nll = _eval_stage1_val(
            model, val_theta, val_jf, val_jm, val_ef, val_emask, device=device
        )
        cur_lr = float(optimizer.param_groups[0]["lr"])

        history["epoch"].append(float(epoch))
        history["train_nll"].append(train_nll)
        history["val_nll"].append(val_nll)
        history["lr"].append(cur_lr)

        print(
            f"[Stage 1] Epoch {epoch:02d}/{tcfg.stage1_epochs:02d} | "
            f"train_nll={train_nll:.4f} | val_nll={val_nll:.4f} "
            f"(prior={prior_s1.prior_nll:.4f}) | lr={cur_lr:.2e}"
        )

        if val_nll < best_val_nll - 1e-5:
            best_val_nll = val_nll
            best_epoch = epoch
            no_improve = 0
            save_checkpoint(
                ckpt_path,
                model,
                cfg,
                feature_stats,
                extra={"stage": 1, "best_epoch": best_epoch, "best_val_nll": best_val_nll, "history": history},
            )
        else:
            no_improve += 1
            if no_improve >= tcfg.stage1_patience:
                print(
                    f"[Stage 1] Early stopping at epoch {epoch} "
                    f"(best epoch {best_epoch}, val_nll={best_val_nll:.4f})"
                )
                break

    # Final-epoch weights too, for comparing the embedding at the end of training with the best-val one.
    save_checkpoint(
        ckpt_path.with_name("stage1_last.pt"),
        model,
        cfg,
        feature_stats,
        extra={"stage": 1, "last_epoch": epoch, "best_epoch": best_epoch, "best_val_nll": best_val_nll, "history": history},
    )
    best_model, _ = load_checkpoint(ckpt_path, cfg, prior_s1, device)
    model.load_state_dict(best_model.state_dict())
    return history


@torch.no_grad()
def _embed_split(
    model: PairsModel,
    split: SplitDataset,
    batch_size: int,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Compute frozen per-event embeddings e_i = t_omega(x_i) once per MC event."""
    model.eval()
    embeddings: dict[str, np.ndarray] = {}
    source = EventSource(split)
    for proc_name in split.process_names():
        out = np.empty((source.num_events(proc_name), model.cfg.embed_dim), dtype=np.float32)
        for sl, jf, jm, ef in source.iter_inputs(proc_name, batch_size):
            t = [torch.from_numpy(a).to(device) for a in (jf, jm, ef)]
            out[sl] = model.embedder(*t).cpu().numpy()
        embeddings[proc_name] = out
    return embeddings


@torch.no_grad()
def _build_shape_basis(
    model: PairsModel,
    split: SplitDataset,
    emb_0: dict[str, np.ndarray],
    feature_stats: FeatureStats,
    jes_sigma: float,
    tes_sigma: float,
    batch_size: int,
    device: torch.device,
) -> dict[str, dict[str, np.ndarray]]:
    """Precompute +/-1 sigma JES/TES finite-difference embedding & acceptance basis."""
    model.eval()
    basis: dict[str, dict[str, np.ndarray]] = {}
    shifts = {
        "jes_p": (math.exp(jes_sigma), 1.0),
        "jes_m": (math.exp(-jes_sigma), 1.0),
        "tes_p": (1.0, math.exp(tes_sigma)),
        "tes_m": (1.0, math.exp(-tes_sigma)),
    }
    source = EventSource(split, featurizer=feature_stats)
    for pname, pool in split.processes.items():
        n = pool.num_events
        shifted_embs: dict[str, np.ndarray] = {}
        shifted_pass: dict[str, np.ndarray] = {}
        for skey, (sj, st) in shifts.items():
            jf_s, jm_s, ef_s, pass_w = source.inputs(pname, None, shift=(sj, st, 0.0))
            outs = []
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                jf = torch.from_numpy(jf_s[start:end]).to(device)
                jm = torch.from_numpy(pool.jet_mask[start:end]).to(device)
                ef = torch.from_numpy(ef_s[start:end]).to(device)
                outs.append(model.embedder(jf, jm, ef).cpu().numpy())
            shifted_embs[skey] = np.concatenate(outs, axis=0) if outs else np.empty((0, model.cfg.embed_dim), dtype=np.float32)
            shifted_pass[skey] = pass_w.astype(np.float64)

        e0 = emb_0[pname].astype(np.float64)
        basis[pname] = {
            "emb_0": e0,
            "d_jes": 0.5 * (shifted_embs["jes_p"] - shifted_embs["jes_m"]).astype(np.float64),
            "d_tes": 0.5 * (shifted_embs["tes_p"] - shifted_embs["tes_m"]).astype(np.float64),
            "pass_0": np.ones(n, dtype=np.float64),
            "pass_jes_p": shifted_pass["jes_p"],
            "pass_jes_m": shifted_pass["jes_m"],
            "pass_tes_p": shifted_pass["tes_p"],
            "pass_tes_m": shifted_pass["tes_m"],
        }
    return basis


def run_stage2(
    model: PairsModel,
    splits: dict[str, SplitDataset],
    prior: UniformPrior2D,
    cfg: PairsConfig,
    device: torch.device,
    nuisance_model: NuisanceModel | None = None,
    feature_stats: FeatureStats | None = None,
) -> dict[str, dict[str, Any]]:
    """Stage 2: freeze the embedder, embed all events once, and cache dataset aggregates.

    Uses ``train_s3`` (disjoint from Stage 1's ``train_s1``) to generate ``agg_train`` so that
    Stage 3 receives strictly out-of-sample embeddings matching ``val`` and ``test``. With
    ``stage2_mc_bootstrap`` the train sets use Poisson(1) MC-weight bootstrap. If the nuisance
    model has shape nuisances, a +/-1 sigma JES/TES embedding basis is precomputed.

    Writes ``stage2_cache/{agg_train,agg_val,agg_test,agg_benchmarks}.pt`` (per-event embeddings are not saved) and
    returns ``{"train", "val", "test", "benchmarks", "_train_agg_sampler"}`` where each aggregate dict
    holds ``theta (n,2)``, ``T_bar (n,l)``, ``N`` and ``N_hh``; ``_train_agg_sampler`` is the
    ``VectorizedAggregateSampler`` used for on-the-fly Stage 3 training.
    """
    nuis = nuisance_model or StatOnlyNuisanceModel()
    model.eval()
    for p in model.embedder.parameters():
        p.requires_grad_(False)

    tcfg = cfg.train
    cache_dir = cfg.output_dir / "stage2_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    all_embeddings: dict[str, dict[str, np.ndarray]] = {}
    # train_s1 (Stage 1's own pool) is never aggregated, so it is not embedded; the embeddings are kept in
    # memory only (a 3+ GB event_embeddings.pt used to be written here, but nothing reads it).
    for split_name in ("train_s3", "val", "test"):
        if split_name not in splits:
            continue
        all_embeddings[split_name] = _embed_split(
            model,
            splits[split_name],
            batch_size=tcfg.stage2_embed_batch_size,
            device=device,
        )

    split_map = {
        "train": ("train_s3", tcfg.stage2_n_train_sets),
        "val": ("val", tcfg.stage2_n_val_sets),
        "test": ("test", tcfg.stage2_n_test_sets),
    }
    aggregates: dict[str, dict[str, Any]] = {}

    for idx, (agg_key, (pool_key, n_sets)) in enumerate(split_map.items()):
        rng = np.random.default_rng(tcfg.seed + 1000 + idx)
        sampler = ProcessSampler(splits[pool_key], nuis, hh_k_factor=cfg.data.hh_k_factor)
        if nuis.has_shape_nuisances() and feature_stats is not None:
            sb = _build_shape_basis(
                model,
                splits[pool_key],
                all_embeddings[pool_key],
                feature_stats,
                jes_sigma=cfg.nuisance.jes_sigma,
                tes_sigma=cfg.nuisance.tes_sigma,
                batch_size=tcfg.stage2_embed_batch_size,
                device=device,
            )
            agg = sampler.sample_aggregated_datasets_with_shape(
                shape_basis=sb,
                prior=prior,
                n_datasets=n_sets,
                rng=rng,
                jes_sigma=cfg.nuisance.jes_sigma,
                tes_sigma=cfg.nuisance.tes_sigma,
                mc_bootstrap=(agg_key == "train" and tcfg.stage2_mc_bootstrap),
                device=device,
            )
            if agg_key == "train":
                aggregates["_train_agg_sampler"] = VectorizedAggregateSampler(
                    process_sampler=sampler,
                    shape_basis=sb,
                    jes_sigma=cfg.nuisance.jes_sigma,
                    tes_sigma=cfg.nuisance.tes_sigma,
                    device=device,
                )
        else:
            agg = sampler.sample_aggregated_datasets(
                embeddings=all_embeddings[pool_key],
                prior=prior,
                n_datasets=n_sets,
                rng=rng,
                mc_bootstrap=(agg_key == "train" and tcfg.stage2_mc_bootstrap),
                device=device,
            )
            if agg_key == "train":
                aggregates["_train_agg_sampler"] = VectorizedAggregateSampler(
                    process_sampler=sampler,
                    embeddings=all_embeddings[pool_key],
                    device=device,
                )
        aggregates[agg_key] = agg
        torch.save(agg, cache_dir / f"agg_{agg_key}.pt")
        print(
            f"[Stage 2] Cached {agg_key} (from {pool_key}) aggregates: n_sets={agg['N'].shape[0]}, "
            f"N range=[{agg['N'].min()}, {agg['N'].max()}], mean N={agg['N'].mean():.1f}, "
            f"mean N_HH={agg['N_hh'].mean():.1f}"
        )

    benchmark_points = np.array(
        [
            [1.0, 1.0],   # Standard Model
            [5.0, -4.0],  # Enhanced negative trilinear
            [3.0, 1.0],   # Scaled SM kinematics
            [2.0, 5.0],   # Soft threshold enhanced positive trilinear
            [6.0, 2.0],   # High mu_HH at destructive interference
            [0.2, 2.0],   # Near background-only (low identifiability of kl)
        ],
        dtype=np.float32,
    )
    in_prior = prior.in_bounds(benchmark_points)
    benchmark_points = benchmark_points[in_prior]
    if len(benchmark_points) > 0:
        test_sampler = ProcessSampler(splits["test"], nuis, hh_k_factor=cfg.data.hh_k_factor)
        rng_bench = np.random.default_rng(tcfg.seed + 9999)
        bench_agg = test_sampler.sample_aggregated_datasets(
            embeddings=all_embeddings["test"],
            prior=prior,
            n_datasets=len(benchmark_points),
            rng=rng_bench,
            fixed_thetas=benchmark_points,
        )
        aggregates["benchmarks"] = bench_agg
        torch.save(bench_agg, cache_dir / "agg_benchmarks.pt")

    return aggregates


@torch.no_grad()
def _eval_stage3_val(
    model: PairsModel,
    val_theta: torch.Tensor,
    val_tbar: torch.Tensor,
    val_counts: torch.Tensor,
    device: torch.device,
    batch_size: int = 512,
) -> float:
    """Mean flow NLL on the val sets; with a training-prior tilt the sets (drawn from the target prior)
    are importance-weighted by pi_train / pi_target so that this estimates the training objective."""
    model.eval()
    total_nll = 0.0
    total_w = 0.0
    for start in range(0, int(val_theta.shape[0]), batch_size):
        th = val_theta[start : start + batch_size].to(device)
        tb = val_tbar[start : start + batch_size].to(device)
        nc = val_counts[start : start + batch_size].to(device)
        w = torch.exp(-model.log_mu_tilt_weight(th))
        total_nll += float((w * model.nll_from_aggregates(th, tb, nc)).sum().item())
        total_w += float(w.sum().item())
    return total_nll / total_w


def train_stage3(
    model: PairsModel,
    agg_train: dict[str, Any],
    agg_val: dict[str, Any],
    prior: UniformPrior2D,
    feature_stats: FeatureStats,
    cfg: PairsConfig,
    device: torch.device,
    train_agg_sampler: VectorizedAggregateSampler | None = None,
) -> dict[str, list[float]]:
    """Stage 3: freeze t_omega and train the dataset-level flow head q(theta | T_bar, N).

    The head is re-initialised unless ``stage3_reinit_head`` is False (always when
    ``stage3_uniform_base``), theta standardisation is reset to the target prior (or the
    Uniform(-1, 1)^2 / logit-mu mapping), and T_bar / log(N+1) standardisation is fitted on
    ``agg_train``. If ``stage3_on_the_fly`` and ``train_agg_sampler`` is given, each epoch draws
    ``stage3_batches_per_epoch`` fresh batches from it; otherwise it trains on the cached
    ``agg_train`` sets (with a warning in the former case). Early stopping on ``agg_val``;
    best model saved to ``cfg.output_dir/checkpoints/stage3_best.pt`` and loaded back into ``model``.
    Returns the history dict (epoch, train_nll, val_nll, lr).
    """
    tcfg = cfg.train
    model.to(device)
    model.embedder.eval()
    for p in model.embedder.parameters():
        p.requires_grad_(False)

    if tcfg.stage3_reinit_head or tcfg.stage3_uniform_base:
        model.reset_flow_head(uniform_base=tcfg.stage3_uniform_base)

    # Restore exact target prior standardization for Stage 3 inference
    if tcfg.stage3_uniform_base:
        # Map [low, high] linearly onto [-1, 1]^2 matching Uniform(-1, 1)^2 base + tail_bound=1.0
        mid = [0.5 * (prior.low[0] + prior.high[0]), 0.5 * (prior.low[1] + prior.high[1])]
        half = [0.5 * prior.ranges[0], 0.5 * prior.ranges[1]]
        model.set_theta_stats(
            torch.tensor(mid, dtype=torch.float32),
            torch.tensor(half, dtype=torch.float32),
            logit_mu=False,
        )
    elif tcfg.stage3_logit_mu:
        model.set_theta_stats(
            torch.tensor([0.0, float(prior.mean[1])], dtype=torch.float32),
            torch.tensor([math.pi / math.sqrt(3.0), float(prior.std[1])], dtype=torch.float32),
            logit_mu=True,
            mu_min=prior.low[0],
            mu_max=prior.high[0],
        )
    else:
        model.set_theta_stats(
            torch.tensor(prior.mean, dtype=torch.float32),
            torch.tensor(prior.std, dtype=torch.float32),
            logit_mu=False,
        )

    # Training prior: the target prior, or one tilted towards low mu_HH (divided back out at inference).
    if tcfg.stage3_mu_tilt_frac > 0.0:
        train_prior: UniformPrior2D = TiltedMuPrior(prior.cfg, tcfg.stage3_mu_tilt_frac, tcfg.stage3_mu_tilt_scale)
        model.set_mu_tilt(tcfg.stage3_mu_tilt_frac, tcfg.stage3_mu_tilt_scale, prior.low[0], prior.high[0])
        print(
            f"[Stage 3] mu-tilted training prior: frac={tcfg.stage3_mu_tilt_frac}, "
            f"scale={tcfg.stage3_mu_tilt_scale} (corrected to the uniform target prior at inference)"
        )
    else:
        train_prior = prior
        model.set_mu_tilt(0.0, tcfg.stage3_mu_tilt_scale, prior.low[0], prior.high[0])

    tbar_train_np = agg_train["T_bar"]
    tbar_mean = torch.from_numpy(tbar_train_np.mean(axis=0)).float()
    tbar_var = tbar_train_np.var(axis=0).astype(np.float64)
    tbar_std = torch.from_numpy(np.sqrt(np.maximum(tbar_var, 1e-10))).float()

    logn_train_np = np.log(agg_train["N"].astype(np.float64) + 1.0)
    logn_mean = torch.tensor([logn_train_np.mean()], dtype=torch.float32)
    logn_std = torch.tensor([max(float(logn_train_np.std()), 1e-6)], dtype=torch.float32)
    model.configure_stage3(tbar_mean, tbar_std, logn_mean, logn_std)

    train_theta = torch.from_numpy(agg_train["theta"]).float()
    train_tbar = torch.from_numpy(agg_train["T_bar"]).float()
    train_counts = torch.from_numpy(agg_train["N"]).long()

    val_theta = torch.from_numpy(agg_val["theta"]).float()
    val_tbar = torch.from_numpy(agg_val["T_bar"]).float()
    val_counts = torch.from_numpy(agg_val["N"]).long()

    if tcfg.stage3_on_the_fly and train_agg_sampler is None:
        print(
            "[Stage 3][WARNING] stage3_on_the_fly is enabled but no on-the-fly aggregate sampler is available "
            "(e.g. --stage stage3 alone does not rebuild it from Stage 2 embeddings); training on the cached "
            "agg_train only. Use --stage all to train with on-the-fly aggregates."
        )
    use_on_the_fly = bool(tcfg.stage3_on_the_fly and train_agg_sampler is not None)
    n_train = int(train_theta.shape[0])
    steps_per_epoch = (
        int(tcfg.stage3_batches_per_epoch)
        if use_on_the_fly
        else max(1, math.ceil(n_train / tcfg.stage3_batch_size))
    )
    total_steps = tcfg.stage3_epochs * steps_per_epoch

    optimizer = torch.optim.AdamW(
        model.flow_head.parameters(),
        lr=tcfg.stage3_lr,
        weight_decay=tcfg.stage3_weight_decay,
    )
    scheduler = _build_warmup_cosine_scheduler(optimizer, total_steps, tcfg.stage3_warmup_frac)

    rng = np.random.default_rng(tcfg.seed + 303)
    history: dict[str, list[float]] = {"epoch": [], "train_nll": [], "val_nll": [], "lr": []}
    best_val_nll = float("inf")
    best_epoch = -1
    no_improve = 0
    ckpt_path = cfg.output_dir / "checkpoints" / "stage3_best.pt"

    for epoch in range(1, tcfg.stage3_epochs + 1):
        model.flow_head.train()
        running_loss = 0.0
        n_batches = 0

        if use_on_the_fly:
            assert train_agg_sampler is not None
            for _ in range(steps_per_epoch):
                th, tb, nc, _ = train_agg_sampler.sample_batch(
                    tcfg.stage3_batch_size,
                    train_prior,
                    rng,
                    mc_bootstrap=tcfg.stage2_mc_bootstrap,
                )
                optimizer.zero_grad(set_to_none=True)
                loss = model.nll_from_aggregates(th, tb, nc).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.flow_head.parameters(), max_norm=tcfg.stage3_grad_clip)
                optimizer.step()
                scheduler.step()

                running_loss += float(loss.item())
                n_batches += 1
        else:
            perm = torch.from_numpy(rng.permutation(n_train))
            for start in range(0, n_train, tcfg.stage3_batch_size):
                idx = perm[start : start + tcfg.stage3_batch_size]
                th = train_theta[idx].to(device)
                tb = train_tbar[idx].to(device)
                nc = train_counts[idx].to(device)

                optimizer.zero_grad(set_to_none=True)
                # cached sets follow the target prior: reweight by pi_train / pi_target (1 when untilted)
                w = torch.exp(-model.log_mu_tilt_weight(th))
                loss = (w * model.nll_from_aggregates(th, tb, nc)).sum() / w.sum()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.flow_head.parameters(), max_norm=tcfg.stage3_grad_clip)
                optimizer.step()
                scheduler.step()

                running_loss += float(loss.item())
                n_batches += 1

        train_nll = running_loss / float(max(1, n_batches))
        val_nll = _eval_stage3_val(model, val_theta, val_tbar, val_counts, device=device)
        cur_lr = float(optimizer.param_groups[0]["lr"])

        history["epoch"].append(float(epoch))
        history["train_nll"].append(train_nll)
        history["val_nll"].append(val_nll)
        history["lr"].append(cur_lr)

        if epoch == 1 or epoch % 5 == 0 or epoch == tcfg.stage3_epochs:
            print(
                f"[Stage 3] Epoch {epoch:02d}/{tcfg.stage3_epochs:02d} | "
                f"train_nll={train_nll:.4f} | val_nll={val_nll:.4f} | "
                f"(prior={prior.prior_nll:.4f}) | lr={cur_lr:.2e}"
            )

        if val_nll < best_val_nll - 1e-5:
            best_val_nll = val_nll
            best_epoch = epoch
            no_improve = 0
            save_checkpoint(
                ckpt_path,
                model,
                cfg,
                feature_stats,
                extra={"stage": 3, "best_epoch": best_epoch, "best_val_nll": best_val_nll, "history": history},
            )
        else:
            no_improve += 1
            if no_improve >= tcfg.stage3_patience:
                print(
                    f"[Stage 3] Early stopping at epoch {epoch} "
                    f"(best epoch {best_epoch}, val_nll={best_val_nll:.4f})"
                )
                break

    best_model, _ = load_checkpoint(ckpt_path, cfg, prior, device)
    model.load_state_dict(best_model.state_dict())
    return history
