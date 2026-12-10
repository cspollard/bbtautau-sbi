"""Neyman-calibrated kl intervals at mu = 1 from the PAIRS posterior alone (HPD-level belt built from toys).

Statistic per toy: h = posterior mass of the conditional density p(kl | mu = 1, data) (flat kl grid, 61 points,
kl in [-5, 10]) at least as high as at the true kl (the HPD level of the truth). A nominal alpha HPD set has
coverage P(h <= alpha). The belt stores, for each true kl, the alpha-quantile a_cal(kl) of h over toys; the
calibrated set for data is {kl : h(kl) <= a_cal(kl)} (coverage alpha by construction at every true kl).

Toys: calibration toys on the TEST pool, validation toys on the independent VAL pool (different MC events), so
pool-to-pool MC noise shows up as residual miscoverage. Nuisance settings: "prior" (rate multipliers drawn from
their priors, --group toys per draw) and "ttbar30" (ttbar rate x1.3, others nominal). Validation is done for
both data settings against the uncalibrated HPD set, the prior-nuisance belt and the ttbar+30% belt.
True kl: 13 points in [-5, 10] plus {-1, 1, 2.4, 5, 8}. Levels 0.68 and 0.95.

Requires (inputs):
  <output-dir>/checkpoints/config.json and stage3_best.pt  (the trained PAIRS run; written by run_pipeline.py; the
      results in findings/2026-12-09-kl-belt-intervals.md use outputs/mu15_lr3) and the cached MC processes of its data config.
  The legacy NominalClassifier (the "nominal-only classifier": SM-trained score) is trained in-process, ~60 s,
  seed 321 (--seed); it is not saved, so reruns retrain it (MPS training need not be bit-for-bit reproducible).

Outputs (<output-dir>/kl_belt/):
  kl_belt.json   validation coverage and median set length per (data setting, true kl, level, uncal/belt)
  belt.npz       the belts (a_cal per true kl, mode and level) and the grids
  kl_belt.png    coverage and length vs true kl, 68% sets
Also provides hpd_level(), imported by the other run_kl_*.py scripts.
Defaults: --n-cal 500, --n-val 300 toys per true kl. Runtime ~16 min on MPS (measured: 959 s).

Example: cd inference && uv run python run_kl_belt.py --device mps --output-dir outputs/mu15_lr3 > outputs/mu15_lr3/kl_belt.log
Finding: findings/2026-12-09-kl-belt-intervals.md
"""
from __future__ import annotations

import argparse, json, time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import logsumexp

import run_z0_map as zm
from pairs_bbtautau.benchmarks import make_theta_grid, sample_full_test_sets
from pairs_bbtautau.config import PairsConfig, resolve_device, seed_everything
from pairs_bbtautau.data import build_splits, load_or_build_process_cache
from pairs_bbtautau.physics import ProcessSampler, UniformPrior2D, build_nuisance_model
from pairs_bbtautau.stages import _embed_split, load_checkpoint
from run_binned_classifier import _pairs_logpost_grid
from run_z0_comparison import per_set_sums

LEVELS = (0.68, 0.95)
EXTRA_KL = (-1.0, 1.0, 2.4, 5.0, 8.0)


def hpd_level(lp: np.ndarray) -> np.ndarray:
    """lp (n, K) conditional log density (unnormalised) -> h (n, K): mass at least as dense as each cell."""
    p = np.exp(lp - logsumexp(lp, axis=1, keepdims=True))
    order = np.argsort(-p, axis=1)
    cs = np.cumsum(np.take_along_axis(p, order, 1), axis=1)
    h = np.empty_like(p)
    np.put_along_axis(h, order, cs, 1)
    return h


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, default=Path("outputs/mu15_lr3"))
    ap.add_argument("--n-cal", type=int, default=500)
    ap.add_argument("--n-val", type=int, default=300)
    ap.add_argument("--group", type=int, default=10, help="Toys sharing one nuisance draw.")
    ap.add_argument("--seed", type=int, default=321)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    t0 = time.time()
    seed_everything(a.seed)
    device = resolve_device(a.device)
    cfg = PairsConfig.load_json(a.output_dir / "checkpoints" / "config.json")
    cfg.output_dir = a.output_dir
    out = a.output_dir / "kl_belt"
    out.mkdir(exist_ok=True)
    prior = UniformPrior2D(cfg.prior)
    splits, fstats = build_splits(load_or_build_process_cache(cfg.data), cfg.data)
    model, _ = load_checkpoint(a.output_dir / "checkpoints" / "stage3_best.pt", cfg, prior, device)
    model.eval()
    nuis = build_nuisance_model(cfg.nuisance)
    sig = cfg.nuisance.log_sigmas
    pools = {}
    for name in ("test", "val"):
        emb = _embed_split(model, splits[name], device=device, batch_size=2048)
        pools[name] = (ProcessSampler(splits[name], nuis, hh_k_factor=cfg.data.hh_k_factor), emb)
    _, kl_grid, _ = make_theta_grid(prior, n_mu=3, n_kl=61)
    dk = float(kl_grid[1] - kl_grid[0])
    kl_true = np.array(sorted(set(np.round(np.linspace(kl_grid[0], kl_grid[-1], 13), 4)) | set(EXTRA_KL)))
    print(f"[belt] setup {time.time()-t0:.0f}s; kl grid {kl_grid[0]:g}..{kl_grid[-1]:g}, {len(kl_true)} belt points", flush=True)

    def toys(pool: str, kl: float, n: int, mode: str, rng) -> np.ndarray:
        """Conditional log posterior on the kl grid at mu=1 for n toys at true (1, kl), shape (n, K)."""
        base, emb = pools[pool]
        lps = []
        for g in range(0, n, a.group):
            m = min(a.group, n - g)
            if mode == "prior":
                psi = {p: float(np.exp(s * rng.normal())) for p, s in sig.items() if s > 0}
            else:
                psi = {"top": 1.3}
            ds = sample_full_test_sets(zm.with_psi(base, psi), prior, fstats, 0, rng, fixed_theta=np.tile([1.0, kl], (m, 1)))
            tb = (per_set_sums(ds, emb) / np.maximum(ds.n_events.astype(np.float64), 1.0)[:, None]).astype(np.float32)
            lps.append(_pairs_logpost_grid(model, tb, ds.n_events, np.array([1.0]), kl_grid, device, batch_size=64)[:, 0, :])
        return np.concatenate(lps)

    ix = lambda k: int(np.argmin(np.abs(kl_grid - k)))  # noqa: E731
    rng = np.random.default_rng(a.seed)

    # --- calibration toys on TEST -> belts ----------------------------------------------------------------
    belts = {}
    for mode in ("prior", "ttbar30"):
        hs = []
        for kl in kl_true:
            h = hpd_level(toys("test", kl, a.n_cal, mode, rng))
            hs.append(h[:, ix(kl)])
        belts[mode] = {lv: np.array([np.quantile(h, lv) for h in hs]) for lv in LEVELS}
        print(f"[belt] belt '{mode}' built {time.time()-t0:.0f}s", flush=True)

    def acal(mode, lv):  # alpha_cal on the fine kl grid
        return np.interp(kl_grid, kl_true, belts[mode][lv])

    # --- validation toys on VAL -----------------------------------------------------------------------------
    res = {}
    for dmode in ("prior", "ttbar30"):
        for kl in kl_true:
            h = hpd_level(toys("val", kl, a.n_val, dmode, rng))
            ht = h[:, ix(kl)]
            for lv in LEVELS:
                r = {"uncal": {"cov": float(np.mean(ht <= lv)), "width": float(np.median((h <= lv).sum(1) * dk))}}
                for bm in ("prior", "ttbar30"):
                    inset = h <= acal(bm, lv)[None, :]
                    r[f"belt_{bm}"] = {"cov": float(np.mean(inset[:, ix(kl)])), "width": float(np.median(inset.sum(1) * dk))}
                res[f"{dmode}/{kl:g}/{lv}"] = r
        print(f"[belt] validated data mode '{dmode}' {time.time()-t0:.0f}s", flush=True)
    np.savez(out / "belt.npz", kl_true=kl_true, kl_grid=kl_grid, **{f"belt_{m}_{lv}": v for m, d in belts.items() for lv, v in d.items()})
    (out / "kl_belt.json").write_text(json.dumps({"levels": LEVELS, "kl_true": kl_true.tolist(), "validation": res}, indent=2))

    # --- plot: coverage and width at 68% -------------------------------------------------------------------
    lv = 0.68
    titles = {"prior": "data: nuisances ~ prior", "ttbar30": "data: ttbar +30%"}
    fig, ax = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for j, dmode in enumerate(("prior", "ttbar30")):
        for key, lab, c in (("uncal", "PAIRS HPD (uncalibrated)", "C3"), ("belt_prior", "belt (prior nuisances)", "C0"), ("belt_ttbar30", "belt (ttbar +30%)", "C2")):
            cov = [res[f"{dmode}/{k:g}/{lv}"][key]["cov"] for k in kl_true]
            wid = [res[f"{dmode}/{k:g}/{lv}"][key]["width"] for k in kl_true]
            ax[0, j].plot(kl_true, cov, "o-", color=c, label=lab)
            ax[1, j].plot(kl_true, wid, "o-", color=c, label=lab)
        ax[0, j].axhline(lv, color="k", ls="--", lw=1)
        ax[0, j].set_title(titles[dmode]); ax[0, j].set_ylim(0, 1.02); ax[0, j].set_ylabel("coverage of 68% set (val pool)")
        ax[1, j].set_ylabel("median total length of 68% set"); ax[1, j].set_xlabel(r"true $\kappa_\lambda$ ($\mu_{HH}=1$)")
    ax[0, 0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "kl_belt.png", dpi=150)
    print(f"[belt] done {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
