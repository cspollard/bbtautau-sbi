"""Cheap Stage 1 sufficiency check: does the frozen embedding t_omega(x) retain the 1-event LLR?

Trains three classifiers (HH at kl=1 vs the nominal background mixture, balanced classes) and
compares them on a held-out test sample (5000 events per class from the test split):
  1. a raw-event oracle (a ``PerEventEmbedder`` with a 1-d output -> logit = ln(p_s/p_b));
  2. a linear probe on the frozen Stage 1 embedding t_omega(x);
  3. a small MLP probe on the frozen embedding.
If t_omega is sufficient for the signal/background question, probes 2-3 should match the oracle
(past good run: AUC within ~0.01-0.02 of the oracle, Pearson r >~ 0.94). Takes ~20 s on MPS.

``--reference PATH`` adds a pretrained ReferenceRatioEnsemble (run_reference_ratio.py) as the
target: its kl=1 ln p_s/p_b is scored on the same test events, and two regression probes (linear and
MLP, MSE on the frozen embedding) are trained onto it. Reports the reference AUC, the Pearson r of
every classifier and probe with the reference, and the regression probes' R^2.

Reads: ``--checkpoint`` (a Stage 1 checkpoint; embed_dim and k_factor are taken from the
``config.json`` next to it -- ``--embed-dim`` is only a fallback when none exists, in which case
k_factor defaults to 3.0 with a warning) and the CSV inputs named by that config.

Writes ``<output-dir>/figs/llr_oracle_vs_embedding.png`` (and ``llr_reference_vs_embedding.png`` with
``--reference``) and ``<output-dir>/llr_embedding_check.json``, and prints the AUCs (raw / linear / MLP)
and the Pearson correlations of the probes with the oracle as JSON on stdout.

Example:
  uv run python check_llr_embedding.py --device mps \\
    --checkpoint outputs/run1/checkpoints/stage1_best.pt --output-dir outputs/run1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pairs_bbtautau.config import DEFAULT_INFERENCE_DIR, DataConfig, ModelConfig, PairsConfig, resolve_device, seed_everything
from pairs_bbtautau.data import build_splits, load_or_build_process_cache
from pairs_bbtautau.models import PerEventEmbedder, ResidualMLPBlock
from pairs_bbtautau.physics import ProcessSampler, UniformPrior2D
from pairs_bbtautau.stages import _embed_split, load_checkpoint


def _roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    order = np.argsort(scores)
    y = labels[order]
    n_pos = float(y.sum())
    n_neg = float(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = np.arange(1, len(y) + 1, dtype=np.float64)
    return float((ranks[y == 1].sum() - 0.5 * n_pos * (n_pos + 1.0)) / (n_pos * n_neg))


def _sample_balanced_raw(
    sampler: ProcessSampler,
    n_per_class: int,
    rng: np.random.Generator,
    ref: dict[str, np.ndarray] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray, np.ndarray | None]:
    # Background: weighted by nominal background mixture
    bkg_probs = np.array([sampler.bkg_yields[b] for b in sampler.backgrounds], dtype=np.float64)
    bkg_probs /= bkg_probs.sum()
    bkg_counts = rng.multinomial(n_per_class, bkg_probs)

    jf_list, jm_list, ef_list, ref_list = [], [], [], []
    for b, cnt in zip(sampler.backgrounds, bkg_counts):
        if cnt <= 0:
            continue
        jf, jm, ef, idx = sampler.source.draw(b, int(cnt), rng)
        jf_list.append(jf), jm_list.append(jm), ef_list.append(ef)
        if ref is not None:
            ref_list.append(ref[b][idx])

    jf, jm, ef, idx = sampler.source.draw(sampler.signal, n_per_class, rng, kl=1.0)
    jf_list.append(jf), jm_list.append(jm), ef_list.append(ef)
    if ref is not None:
        ref_list.append(ref[sampler.signal][idx])

    jf = torch.from_numpy(np.concatenate(jf_list, axis=0))
    jm = torch.from_numpy(np.concatenate(jm_list, axis=0))
    ef = torch.from_numpy(np.concatenate(ef_list, axis=0))
    y = np.concatenate([np.zeros(n_per_class, dtype=np.float32), np.ones(n_per_class, dtype=np.float32)])
    return jf, jm, ef, y, (np.concatenate(ref_list) if ref is not None else None)


def _sample_balanced_emb(
    sampler: ProcessSampler,
    embs: dict[str, np.ndarray],
    n_per_class: int,
    rng: np.random.Generator,
    ref: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    bkg_probs = np.array([sampler.bkg_yields[b] for b in sampler.backgrounds], dtype=np.float64)
    bkg_probs /= bkg_probs.sum()
    bkg_counts = rng.multinomial(n_per_class, bkg_probs)
    parts, ref_parts = [], []
    for b, cnt in zip(sampler.backgrounds, bkg_counts):
        if cnt > 0:
            idx = sampler._draw_process_indices(b, int(cnt), 1.0, rng)
            parts.append(embs[b][idx])
            if ref is not None:
                ref_parts.append(ref[b][idx])
    sig_idx = sampler._draw_process_indices(sampler.signal, n_per_class, 1.0, rng)
    parts.append(embs[sampler.signal][sig_idx])
    if ref is not None:
        ref_parts.append(ref[sampler.signal][sig_idx])
    x = np.concatenate(parts, axis=0)
    y = np.concatenate([np.zeros(n_per_class, dtype=np.float32), np.ones(n_per_class, dtype=np.float32)])
    return x, y, (np.concatenate(ref_parts).astype(np.float32) if ref is not None else None)


def _make_probe(d: int, kind: str) -> nn.Module:
    if kind == "linear":
        return nn.Linear(d, 1)
    return nn.Sequential(nn.Linear(d, 64), nn.LayerNorm(64), nn.SiLU(), ResidualMLPBlock(64), nn.SiLU(), nn.Linear(64, 1))


def _train_probe(
    clf: nn.Module,
    train_sampler: ProcessSampler,
    val_sampler: ProcessSampler,
    embs: dict[str, dict[str, np.ndarray]],
    rng: np.random.Generator,
    device: torch.device,
    steps: int,
    ref: dict[str, dict[str, np.ndarray]] | None = None,
) -> nn.Module:
    """Balanced BCE on the labels, or (``ref`` given) MSE regression onto the reference ln p_s/p_b."""

    def loss_fn(out: torch.Tensor, y: np.ndarray, r: np.ndarray | None) -> torch.Tensor:
        if r is None:
            return F.binary_cross_entropy_with_logits(out, torch.from_numpy(y).to(device))
        return F.mse_loss(out, torch.from_numpy(r).to(device))

    opt_c = torch.optim.AdamW(clf.parameters(), lr=3e-3, weight_decay=1e-4)
    vx, vy, vr = _sample_balanced_emb(val_sampler, embs["val"], 4096, rng, None if ref is None else ref["val"])
    vx_t = torch.from_numpy(vx).to(device)
    best_c, best_st = float("inf"), None
    for _ in range(steps):
        clf.train()
        tx, ty, tr = _sample_balanced_emb(train_sampler, embs["train_s3"], 1024, rng, None if ref is None else ref["train_s3"])
        loss = loss_fn(clf(torch.from_numpy(tx).to(device)).squeeze(-1), ty, tr)
        opt_c.zero_grad(set_to_none=True)
        loss.backward()
        opt_c.step()
        clf.eval()
        with torch.no_grad():
            vl = float(loss_fn(clf(vx_t).squeeze(-1), vy, vr).item())
        if vl < best_c:
            best_c = vl
            best_st = {k: v.detach().cpu().clone() for k, v in clf.state_dict().items()}
    clf.load_state_dict(best_st)
    return clf.eval()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_INFERENCE_DIR / "outputs/checkpoints/stage1_best.pt", help="Stage 1 checkpoint to probe (config.json is read from its directory).")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_INFERENCE_DIR / "outputs", help="Run directory; the figure is written to <output-dir>/figs/.")
    p.add_argument("--embed-dim", type=int, default=None, help="Only used when no config.json sits next to the checkpoint.")
    p.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto", help="Torch device.")
    p.add_argument("--epochs", type=int, default=15, help="Training epochs for the raw-event oracle (60 batches each).")
    p.add_argument("--seed", type=int, default=123, help="Global RNG seed.")
    p.add_argument("--reference", type=Path, default=None, help="Pretrained ReferenceRatioEnsemble (.pt); adds reference comparisons and regression probes.")
    p.add_argument("--probe-steps", type=int, default=200, help="Training steps for each embedding probe.")
    args = p.parse_args()

    seed_everything(args.seed)
    device = resolve_device(args.device)
    saved_cfg_path = args.checkpoint.parent / "config.json"
    if saved_cfg_path.exists():
        cfg = PairsConfig.load_json(saved_cfg_path)
        print(f"[check_llr] Loaded config from {saved_cfg_path} (embed_dim={cfg.model.embed_dim}, k_factor={cfg.data.hh_k_factor})")
    else:
        print(f"[check_llr][WARNING] {saved_cfg_path} not found; using defaults (k_factor=3.0, embed_dim={args.embed_dim or 16}).")
        cfg = PairsConfig(data=DataConfig(hh_k_factor=3.0), model=ModelConfig(embed_dim=args.embed_dim or 16))
    prior = UniformPrior2D(cfg.prior)

    processes = load_or_build_process_cache(cfg.data)
    splits, _ = build_splits(processes, cfg.data)
    train_sampler = ProcessSampler(splits["train_s3"], hh_k_factor=cfg.data.hh_k_factor)
    val_sampler = ProcessSampler(splits["val"], hh_k_factor=cfg.data.hh_k_factor)
    test_sampler = ProcessSampler(splits["test"], hh_k_factor=cfg.data.hh_k_factor)

    # 1. Load frozen PAIRS Stage 1 embedder and embed train_s3 / val / test
    pairs_model, _ = load_checkpoint(args.checkpoint, cfg, prior, device)
    pairs_model.eval()
    embs = {k: _embed_split(pairs_model, splits[k], batch_size=2048, device=device) for k in ("train_s3", "val", "test")}
    ref = None
    if args.reference is not None:
        from pairs_bbtautau.reference_ratio import ReferenceRatioEnsemble

        scorer = ReferenceRatioEnsemble.load(args.reference, device=device).scorer(kl=1.0)
        ref = {k: {pn: scorer.score_pool(pool, device) for pn, pool in splits[k].processes.items()}
               for k in ("train_s3", "val", "test")}
        print(f"[check_llr] reference ensemble scored ({args.reference})")

    # 2. Train raw-event oracle classifier d_raw(x) -> logit = ln(p_s / p_b)
    oracle_cfg = ModelConfig(embed_dim=1)
    oracle = PerEventEmbedder(train_sampler.source.jet_dim, train_sampler.source.evt_dim, oracle_cfg).to(device)
    opt_raw = torch.optim.AdamW(oracle.parameters(), lr=5e-4, weight_decay=5e-4)
    rng = np.random.default_rng(args.seed)

    val_jf, val_jm, val_ef, val_y_np, _ = _sample_balanced_raw(val_sampler, 4096, rng)
    val_y = torch.from_numpy(val_y_np).to(device)
    best_val, best_oracle = float("inf"), None

    for ep in range(1, args.epochs + 1):
        oracle.train()
        for _ in range(60):
            jf, jm, ef, y_np, _ = _sample_balanced_raw(train_sampler, 256, rng)
            logits = oracle(jf.to(device), jm.to(device), ef.to(device)).squeeze(-1)
            loss = F.binary_cross_entropy_with_logits(logits, torch.from_numpy(y_np).to(device))
            opt_raw.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(oracle.parameters(), 1.0)
            opt_raw.step()
        oracle.eval()
        with torch.no_grad():
            v_logits = oracle(val_jf.to(device), val_jm.to(device), val_ef.to(device)).squeeze(-1)
            v_loss = float(F.binary_cross_entropy_with_logits(v_logits, val_y).item())
        if v_loss < best_val:
            best_val = v_loss
            best_oracle = {k: v.detach().cpu().clone() for k, v in oracle.state_dict().items()}
    oracle.load_state_dict(best_oracle)
    oracle.eval()

    # 3. Train linear and MLP classifiers (and, with --reference, regressors) on frozen t_omega(x)
    d_emb = cfg.model.embed_dim
    probes = {
        kind: _train_probe(_make_probe(d_emb, kind).to(device), train_sampler, val_sampler, embs, rng, device, args.probe_steps)
        for kind in ("linear", "mlp")
    }
    if ref is not None:
        for kind in ("linear", "mlp"):
            probes[f"{kind}_reg"] = _train_probe(
                _make_probe(d_emb, kind).to(device), train_sampler, val_sampler, embs, rng, device, args.probe_steps, ref=ref
            )

    # 4. Evaluate all three on identical held-out test sample
    test_jf, test_jm, test_ef, test_y_np, llr_ref = _sample_balanced_raw(
        test_sampler, 5000, np.random.default_rng(args.seed + 99), None if ref is None else ref["test"]
    )
    with torch.no_grad():
        llr_raw = oracle(test_jf.to(device), test_jm.to(device), test_ef.to(device)).squeeze(-1).cpu().numpy()
        test_emb = pairs_model.embedder(test_jf.to(device), test_jm.to(device), test_ef.to(device))
        preds = {k: clf(test_emb).squeeze(-1).cpu().numpy() for k, clf in probes.items()}
    llr_lin, llr_mlp = preds["linear"], preds["mlp"]

    def corr(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.corrcoef(a, b)[0, 1])

    metrics = {
        "auc_raw_oracle": _roc_auc(llr_raw, test_y_np),
        "auc_emb_linear": _roc_auc(llr_lin, test_y_np),
        "auc_emb_mlp": _roc_auc(llr_mlp, test_y_np),
        "pearson_raw_vs_lin": corr(llr_raw, llr_lin),
        "pearson_raw_vs_mlp": corr(llr_raw, llr_mlp),
    }
    if llr_ref is not None:
        metrics["auc_reference"] = _roc_auc(llr_ref, test_y_np)
        metrics["pearson_ref_vs_raw_oracle"] = corr(llr_ref, llr_raw)
        for k, v in preds.items():
            metrics[f"pearson_ref_vs_{k}"] = corr(llr_ref, v)
        for kind in ("linear", "mlp"):
            v = preds[f"{kind}_reg"]
            metrics[f"auc_emb_{kind}_reg"] = _roc_auc(v, test_y_np)
            metrics[f"r2_ref_{kind}_reg"] = float(1.0 - np.mean((v - llr_ref) ** 2) / np.var(llr_ref))
            metrics[f"rmse_ref_{kind}_reg"] = float(np.sqrt(np.mean((v - llr_ref) ** 2)))
        metrics["reference"] = str(args.reference)
    metrics["checkpoint"] = str(args.checkpoint)
    print(json.dumps(metrics, indent=2))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "llr_embedding_check.json").write_text(json.dumps(metrics, indent=2))

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    bkg_m = test_y_np == 0
    sig_m = test_y_np == 1
    for ax, pred, title, r in [
        (axes[0], llr_lin, "Linear on PAIRS $t_\\omega(x)$", metrics["pearson_raw_vs_lin"]),
        (axes[1], llr_mlp, "MLP on PAIRS $t_\\omega(x)$", metrics["pearson_raw_vs_mlp"]),
    ]:
        ax.scatter(llr_raw[bkg_m], pred[bkg_m], s=5, alpha=0.25, label="Background", color="#3b6ea5")
        ax.scatter(llr_raw[sig_m], pred[sig_m], s=5, alpha=0.25, label="HH (SM)", color="#d95f02")
        lims = [min(llr_raw.min(), pred.min()), max(llr_raw.max(), pred.max())]
        ax.plot(lims, lims, "k--", lw=1.2, label="$y = x$")
        ax.set_xlabel(r"Raw-Event Oracle $\ln(p_s / p_b)$")
        ax.set_ylabel(r"Embedding Classifier $\ln(p_s / p_b)$")
        ax.set_title(f"{title} ($r = {r:.3f}$)")
        ax.legend(markerscale=3)
    fig.suptitle(
        f"Test AUC: Raw Oracle = {metrics['auc_raw_oracle']:.3f} | "
        f"Emb Linear = {metrics['auc_emb_linear']:.3f} | Emb MLP = {metrics['auc_emb_mlp']:.3f}"
    )
    fig.tight_layout()
    figs_dir = args.output_dir / "figs"
    figs_dir.mkdir(parents=True, exist_ok=True)
    out_fig = figs_dir / "llr_oracle_vs_embedding.png"
    fig.savefig(out_fig, dpi=150)
    plt.close(fig)
    print(f"Saved {out_fig}")

    if llr_ref is not None:
        panels = [("raw oracle", llr_raw), ("linear clf", llr_lin), ("MLP clf", llr_mlp),
                  ("linear reg", preds["linear_reg"]), ("MLP reg", preds["mlp_reg"])]
        fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.2))
        for ax, (title, v) in zip(axes, panels):
            ax.scatter(llr_ref[bkg_m], v[bkg_m], s=4, alpha=0.25, color="#3b6ea5", label="Background")
            ax.scatter(llr_ref[sig_m], v[sig_m], s=4, alpha=0.25, color="#d95f02", label="HH (SM)")
            lims = [min(llr_ref.min(), v.min()), max(llr_ref.max(), v.max())]
            ax.plot(lims, lims, "k--", lw=1.0)
            ax.set_xlabel(r"Reference ensemble $\ln(p_s/p_b)$")
            ax.set_title(f"{title} ($r = {corr(llr_ref, v):.3f}$)")
        axes[0].set_ylabel(r"$\ln(p_s/p_b)$ estimate")
        axes[0].legend(markerscale=3)
        fig.tight_layout()
        out_fig = figs_dir / "llr_reference_vs_embedding.png"
        fig.savefig(out_fig, dpi=150)
        plt.close(fig)
        print(f"Saved {out_fig}")


if __name__ == "__main__":
    main()
