"""Does the PAIRS set summary N*Tbar linearly contain everything the binned classifier fit uses?

Purpose
-------
The binned fit sees per-set histogram counts n_k of the per-event score ln(1 + (s/b) p_s/p_b); at small
mu its power is close to the unbinned yield-weighted sum S_yield = sum_i ln(1 + (s/b) p_s/p_b)(x_i).
If a linear map of [N*Tbar, N, 1] reproduces S_yield (and the n_k), the information is in the embedding
and any power loss happens in the Stage 3 flow head. This script answers that with linear probes,
without retraining anything.

Targets (per pseudo-dataset)
  S_raw     sum_i ln(1 + p_s/p_b)
  S_yield   sum_i ln(1 + (s/b) p_s/p_b)   (the binned fit's per-event score)
  counts    the binned fit's histogram counts n_k (k = 1..n_bins)

Probe training ensembles (``train_s3``, nominal nuisances; disjoint from the test split)
  prior     theta ~ prior (as in run_z0_comparison.py)
  local     half mu = 0 (kl ~ prior), half SM (mu = 1, kl = 1): the discovery regime
Pearson r is reported on a held-out 20% of each ensemble, and for the prior-fitted probe also on the
local ensemble (a global r is inflated by the spread of mu across the prior).

Calibrated Z0 (nominal nuisances, test split, empirical null as in run_z0_comparison.py) for
  S_raw, S_yield                         classifier statistics
  probe_raw, probe_yield                 [N*Tbar, N, 1] -> S_raw / S_yield, fitted on the prior ensemble
  probe_yield_local                      same, fitted on the local ensemble
  lin_emb                                best linear discriminant of [N*Tbar, N, 1] (ridge regression of
                                         the label mu in {0,1} on the local ensemble)
  lin_counts                             same on the binned-fit counts [n_k, N, 1]
lin_emb vs lin_counts is the cleanest comparison: the best a linear read-out of the embedding can do vs
the best a linear read-out of the binned fit's inputs can do. If lin_emb ~ lin_counts while PAIRS Z0
(run_z0_comparison.py) is lower, the flow head is losing information.

Likelihood-ratio ladder (same test sets), for the PAIRS posterior and the binned fit (``binned_nom``),
on run_z0_comparison.py's (mu, kl) grid, which contains mu = 1 and kl = 1:
  *_simple     log p(mu=1, kl=1) - log p(mu=0, kl=1)          SM vs background only (simple vs simple)
  *_prof_mu    max_mu log p(mu, kl=1) - log p(mu=0, kl=1)      mu fitted, kl fixed at 1
  *_marg_kl    log p_marg(mu=1) - log p_marg(mu=0)             kl marginalised (flat), mu fixed at 1
  *_q0         max_mu log p_marg(mu) - log p_marg(mu=0)        what run_z0_comparison.py uses
At mu = 0 the likelihood does not depend on kl, so the PAIRS posterior is flat in kl there up to
approximation error. pairs_simple vs lin_emb separates flow-head error from the cost of the composite test.

Inputs: --output-dir with checkpoints/config.json and stage3_best.pt (only the embedder is used).
Output: <output-dir>/probe_sufficiency/probe_sufficiency.json and a printed summary.
--reference PATH loads a pretrained ReferenceRatioEnsemble (kl=1 scorer) instead of training the legacy
classifier; recorded as `classifier` in the json.

Example
  cd inference && uv run python run_probe_sufficiency.py --device mps --output-dir outputs/mu30
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from pairs_bbtautau.benchmarks import (
    BinnedClassifierNuisanceModel,
    make_theta_grid,
    sample_full_test_sets,
    get_nominal_scorer,
)
from pairs_bbtautau.config import PairsConfig, resolve_device, seed_everything
from pairs_bbtautau.data import build_splits, load_or_build_process_cache
from pairs_bbtautau.physics import ProcessSampler, StatOnlyNuisanceModel, UniformPrior2D
from pairs_bbtautau.stages import _embed_split, load_checkpoint
from run_binned_classifier import _mu_marginal_logp, _pairs_logpost_grid
from run_z0_comparison import counts_for, empirical_z, per_set_sums, quant, shifted_sampler

LADDER = ("simple", "prof_mu", "marg_kl", "q0")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Linear-probe test: does N*Tbar contain the binned classifier fit's information?",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--output-dir", type=Path, required=True, help="PAIRS run dir (checkpoints/config.json + stage3_best.pt).")
    p.add_argument("--n-probe-train", type=int, default=4000, help="Sets per probe training ensemble (prior, local).")
    p.add_argument("--n-null", type=int, default=4000, help="mu=0 test sets for the empirical null.")
    p.add_argument("--n-sm", type=int, default=2000, help="SM test sets.")
    p.add_argument("--probe-ridge", type=float, default=1e-3, help="Relative ridge strength.")
    p.add_argument("--n-bins", type=int, default=25, help="As in run_z0_comparison.py.")
    p.add_argument("--min-sb-per-bin", type=float, default=0.5, help="As in run_z0_comparison.py.")
    p.add_argument("--clf-epochs", type=int, default=30)
    p.add_argument("--clf-batches", type=int, default=150)
    p.add_argument("--clf-patience", type=int, default=10)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--n-mu-grid", type=int, default=41, help="As in run_z0_comparison.py (must contain mu = 1).")
    p.add_argument("--n-kl-grid", type=int, default=31, help="As in run_z0_comparison.py (must contain kl = 1).")
    p.add_argument("--no-mc-stat", action="store_true", help="As in run_z0_comparison.py.")
    p.add_argument("--reference", type=Path, default=None,
                   help="Pretrained ReferenceRatioEnsemble file (pairs_bbtautau/reference_ratio.py); if given, use its kl=1 scorer instead of training the legacy NominalClassifier.")
    p.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    return p.parse_args()


class Ridge:
    """Standardised ridge regression y ~ w.x + c (fit statistics frozen at fit time)."""

    def __init__(self, xs: np.ndarray, ys: np.ndarray, lam: float):
        self.mean, self.std = xs.mean(0), xs.std(0) + 1e-12
        z = (xs - self.mean) / self.std
        self.ym = ys.mean(0)
        self.w = np.linalg.solve(z.T @ z + lam * len(z) * np.eye(z.shape[1]), z.T @ (ys - self.ym))

    def __call__(self, xs: np.ndarray) -> np.ndarray:
        return ((xs - self.mean) / self.std) @ self.w + self.ym


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a, b)[0, 1])


def main() -> None:
    t_start = time.time()
    args = parse_args()
    seed_everything(args.seed)
    device = resolve_device(args.device)
    cfg = PairsConfig.load_json(args.output_dir / "checkpoints" / "config.json")
    out_dir = args.output_dir / "probe_sufficiency"
    out_dir.mkdir(parents=True, exist_ok=True)
    prior = UniformPrior2D(cfg.prior)

    processes = load_or_build_process_cache(cfg.data)
    splits, fstats = build_splits(processes, cfg.data)
    model, _ = load_checkpoint(args.output_dir / "checkpoints" / "stage3_best.pt", cfg, prior, device)
    model.eval()
    emb = {n: _embed_split(model, splits[n], device=device, batch_size=2048) for n in ("test", "train_s3")}

    # Same classifier and binning as run_z0_comparison.py (same seed and arguments).
    clf, clf_info = get_nominal_scorer(
        args.reference, splits["train_s1"], splits["val"], cfg.model, device, hh_k_factor=cfg.data.hh_k_factor,
        epochs=args.clf_epochs, batches_per_epoch=args.clf_batches, patience=args.clf_patience, seed=args.seed,
    )
    tmpl = ProcessSampler(splits["train_s3"], StatOnlyNuisanceModel(), hh_k_factor=cfg.data.hh_k_factor, feature_stats=fstats)
    b_nom = BinnedClassifierNuisanceModel(clf, tmpl, fstats, StatOnlyNuisanceModel(), device, n_nuis_samples=1,
                                          n_bins=args.n_bins, min_sb_per_bin=args.min_sb_per_bin, seed=args.seed)
    logit = {
        n: {p: clf.score_pool(pool, device).astype(np.float64)
            for p, pool in splits[n].processes.items()}
        for n in ("test", "train_s3")
    }
    f_raw = {n: {p: np.log1p(np.exp(np.clip(l, -30, 30))) for p, l in d.items()} for n, d in logit.items()}
    f_yield = {n: {p: b_nom.transform_scores(l) for p, l in d.items()} for n, d in logit.items()}
    print(f"[probe] classifier + {b_nom.n_bins}-bin binning ready ({time.time() - t_start:.0f}s)", flush=True)

    mu_grid, kl_grid, _ = make_theta_grid(prior, n_mu=args.n_mu_grid, n_kl=args.n_kl_grid)
    i_mu1 = int(np.argmin(np.abs(mu_grid - 1.0)))
    i_kl1 = int(np.argmin(np.abs(kl_grid - 1.0)))
    assert mu_grid[0] == 0.0 and abs(mu_grid[i_mu1] - 1.0) < 1e-9 and abs(kl_grid[i_kl1] - 1.0) < 1e-9

    def ladder(lp: np.ndarray) -> dict[str, np.ndarray]:
        """The four log-ratio statistics from log p on the (mu, kl) grid, shape (n_sets, n_mu, n_kl)."""
        at1 = lp[:, :, i_kl1]
        marg = _mu_marginal_logp(lp, kl_grid)
        return {
            "simple": at1[:, i_mu1] - at1[:, 0],
            "prof_mu": at1.max(axis=1) - at1[:, 0],
            "marg_kl": marg[:, i_mu1] - marg[:, 0],
            "q0": marg.max(axis=1) - marg[:, 0],
        }

    def features(
        split_name: str, theta: np.ndarray, rng: np.random.Generator, smp, with_ladder: bool = False
    ) -> dict[str, np.ndarray]:
        keys = ["emb", "counts", "S_raw", "S_yield", "N"]
        if with_ladder:
            keys += [f"{m}_{l}" for m in ("pairs", "binned") for l in LADDER]
        out: dict[str, list[np.ndarray]] = {k: [] for k in keys}
        for s in range(0, len(theta), 500):
            ds = sample_full_test_sets(smp, prior, fstats, 0, rng, fixed_theta=theta[s : s + 500])
            n_ev = ds.n_events.astype(np.float64)[:, None]
            out["emb"].append(np.concatenate([per_set_sums(ds, emb[split_name]), n_ev], axis=1))
            out["counts"].append(np.concatenate([counts_for(ds, f_yield[split_name], b_nom.bin_edges), n_ev], axis=1))
            out["S_raw"].append(per_set_sums(ds, f_raw[split_name]))
            out["S_yield"].append(per_set_sums(ds, f_yield[split_name]))
            out["N"].append(n_ev[:, 0])
            if with_ladder:
                tb = (per_set_sums(ds, emb[split_name]) / np.maximum(n_ev, 1.0)).astype(np.float32)
                lps = {
                    "pairs": _pairs_logpost_grid(model, tb, ds.n_events, mu_grid, kl_grid, device),
                    "binned": np.concatenate([
                        b_nom.log_likelihood_grid(out["counts"][-1][c : c + 50, :-1], mu_grid, kl_grid,
                                                  include_mc_stat=not args.no_mc_stat)
                        for c in range(0, len(n_ev), 50)
                    ]),
                }
                for m, lp in lps.items():
                    for l, v in ladder(lp).items():
                        out[f"{m}_{l}"].append(v)
        return {k: np.concatenate(v) for k, v in out.items()}

    def theta_null(n: int, rng: np.random.Generator) -> np.ndarray:
        return np.stack([np.zeros(n), rng.uniform(prior.low[1], prior.high[1], size=n)], axis=-1)

    def theta_local(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        th = np.concatenate([theta_null(n // 2, rng), np.tile([1.0, 1.0], (n - n // 2, 1))])
        return th, (th[:, 0] > 0).astype(np.float64)

    # ---- probe training ensembles on train_s3 --------------------------------------------------------
    rng = np.random.default_rng(args.seed + 1)
    smp_tr, _ = shifted_sampler(splits["train_s3"], cfg, {})
    tr_prior = features("train_s3", prior.sample(args.n_probe_train, rng=rng), rng, smp_tr)
    th_loc, y_loc = theta_local(args.n_probe_train, rng)
    tr_local = features("train_s3", th_loc, rng, smp_tr)
    print(f"[probe] training ensembles sampled ({time.time() - t_start:.0f}s)", flush=True)

    lam = args.probe_ridge
    n_fit = int(0.8 * args.n_probe_train)
    perm = rng.permutation(args.n_probe_train)
    fit_i, held_i = perm[:n_fit], perm[n_fit:]
    report: dict = {"heldout_pearson": {}}
    for ens_name, ens in (("prior", tr_prior), ("local", tr_local)):
        for tgt in ("S_raw", "S_yield"):
            pr = Ridge(ens["emb"][fit_i], ens[tgt][fit_i], lam)
            rec = {"heldout": pearson(pr(ens["emb"][held_i]), ens[tgt][held_i])}
            if ens_name == "prior":
                rec["on_local"] = pearson(pr(tr_local["emb"]), tr_local[tgt])
            report["heldout_pearson"][f"{ens_name}/{tgt}"] = rec
        # every histogram count (excluding the N column) from the embedding
        pc = Ridge(ens["emb"][fit_i], ens["counts"][fit_i, :-1], lam)
        pred = pc(ens["emb"][held_i])
        report["heldout_pearson"][f"{ens_name}/counts"] = [
            pearson(pred[:, k], ens["counts"][held_i, k]) for k in range(pred.shape[1])
        ]
    for k, v in report["heldout_pearson"].items():
        if isinstance(v, dict):
            print(f"[probe] Pearson r  {k:16s} " + "  ".join(f"{a}={b:.4f}" for a, b in v.items()))
        else:
            print(f"[probe] Pearson r  {k:16s} per-bin min={min(v):.3f} median={float(np.median(v)):.3f}")

    probes = {
        "probe_raw": ("emb", Ridge(tr_prior["emb"], tr_prior["S_raw"], lam)),
        "probe_yield": ("emb", Ridge(tr_prior["emb"], tr_prior["S_yield"], lam)),
        "probe_yield_local": ("emb", Ridge(tr_local["emb"], tr_local["S_yield"], lam)),
        "lin_emb": ("emb", Ridge(tr_local["emb"], y_loc, lam)),
        "lin_counts": ("counts", Ridge(tr_local["counts"], y_loc, lam)),
    }

    # ---- calibrated Z0 on the test split, nominal nuisances -------------------------------------------
    rng_t = np.random.default_rng(args.seed + 1000)
    smp_te, _ = shifted_sampler(splits["test"], cfg, {})
    te_null = features("test", theta_null(args.n_null, rng_t), rng_t, smp_te, with_ladder=True)
    te_sm = features("test", np.tile([1.0, 1.0], (args.n_sm, 1)), rng_t, smp_te, with_ladder=True)
    rng_cal = np.random.default_rng(args.seed + 99)
    z0: dict[str, list[float]] = {}
    for name in ("S_raw", "S_yield"):
        z0[name] = quant(empirical_z(te_sm[name], te_null[name], rng_cal)[1])
    for name, (key, pr) in probes.items():
        z0[name] = quant(empirical_z(pr(te_sm[key]), pr(te_null[key]), rng_cal)[1])
    for m in ("pairs", "binned"):
        for l in LADDER:
            z0[f"{m}_{l}"] = quant(empirical_z(te_sm[f"{m}_{l}"], te_null[f"{m}_{l}"], rng_cal)[1])
    report["z0_sm_nominal_q16_q50_q84"] = z0
    report["mean_N_null"] = float(te_null["N"].mean())
    report["classifier"] = clf_info
    report["n_bins"] = int(b_nom.n_bins)
    report["args"] = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    report["runtime_s"] = time.time() - t_start

    print("\n=== median calibrated Z0 on SM sets [16%,84%], nominal nuisances ===")
    for name, q in z0.items():
        print(f"  {name:18s} {q[1]:5.2f} [{q[0]:5.2f},{q[2]:5.2f}]")
    (out_dir / "probe_sufficiency.json").write_text(json.dumps(report, indent=2))
    print(f"[probe] saved {out_dir}/probe_sufficiency.json; runtime {report['runtime_s'] / 60:.1f} min")


if __name__ == "__main__":
    main()
