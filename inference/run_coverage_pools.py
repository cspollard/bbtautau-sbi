"""Prior-averaged PAIRS coverage (ACAUC) on sets drawn from different MC event pools.

Separates the flow head's fit from MC-template generalisation. Sets are drawn with theta and the
rate nuisances from the prior, from:

  train_s3+boot  the Stage 3 training pool with the Poisson(1) MC-weight bootstrap: exactly the Stage 3
                 training distribution, so this tests the flow fit alone;
  train_s3       the same pool without bootstrap;
  test           the held-out pool without bootstrap (what the cached Stage 2 test sets are);
  test+boot      the held-out pool with bootstrap.

Both pools use the same random stream, so the thetas and nuisances match across rows. Shape nuisances
are not supported. Writes ``<output-dir>/coverage_pools.json``.

Usage (from ``inference/``)::

    PYTHONPATH=. uv run python run_coverage_pools.py --output-dir outputs/p3_thin_s23 --n-sets 4000
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from pairs_bbtautau.config import PairsConfig, resolve_device, seed_everything
from pairs_bbtautau.data import build_splits, load_or_build_process_cache
from pairs_bbtautau.metrics import evaluate_stage3_model
from pairs_bbtautau.physics import ProcessSampler, UniformPrior2D, VectorizedAggregateSampler, build_nuisance_model
from pairs_bbtautau.stages import _embed_split, load_checkpoint


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--output-dir", type=Path, required=True, help="Pipeline run directory with checkpoints/.")
    p.add_argument("--n-sets", type=int, default=4000, help="Prior sets per pool and bootstrap setting.")
    p.add_argument("--device", default="mps")
    p.add_argument("--seed", type=int, default=777)
    p.add_argument("--set-seed", type=int, default=4242, help="Seed of the set stream (shared by all rows).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = resolve_device(args.device)
    out_dir = args.output_dir
    cfg = PairsConfig.load_json(out_dir / "checkpoints" / "config.json")
    cfg.output_dir = out_dir
    prior = UniformPrior2D(cfg.prior)
    nuis = build_nuisance_model(cfg.nuisance)
    if nuis.has_shape_nuisances():
        raise SystemExit("shape nuisances are not supported")
    processes = load_or_build_process_cache(cfg.data)
    splits, _ = build_splits(processes, cfg.data)
    model, _ = load_checkpoint(out_dir / "checkpoints" / "stage3_best.pt", cfg, prior, device)
    model.eval()

    res: dict[str, dict[str, float]] = {}
    for pool in ("train_s3", "test"):
        t0 = time.time()
        emb = _embed_split(model, splits[pool], device=device, batch_size=2048)
        ps = ProcessSampler(splits[pool], nuis, hh_k_factor=cfg.data.hh_k_factor)
        vs = VectorizedAggregateSampler(process_sampler=ps, embeddings=emb, device=device)
        for boot in (True, False):
            rng = np.random.default_rng(args.set_seed)
            agg = vs.sample_datasets(prior, args.n_sets, rng, mc_bootstrap=boot)
            r = evaluate_stage3_model(model, prior, agg, device)
            key = f"{pool}{'+boot' if boot else ''}"
            a = r.alpha_grid
            i68, i95 = int(np.argmin(abs(a - 0.68))), int(np.argmin(abs(a - 0.95)))
            res[key] = dict(
                nll=r.test_nll,
                acauc_2d=r.acauc_2d_hpd,
                acauc_mu=r.acauc_mu_marginal,
                acauc_kl=r.acauc_kl_marginal,
                cov68_2d=float(r.cov_2d_hpd[i68]),
                cov68_mu=float(r.cov_mu_marginal[i68]),
                cov68_kl=float(r.cov_kl_marginal[i68]),
                cov95_2d=float(r.cov_2d_hpd[i95]),
                cov95_kl=float(r.cov_kl_marginal[i95]),
                mean_cov_minus_alpha_2d=float(np.mean(r.cov_2d_hpd - a)),
            )
            print(key, {k: round(v, 4) for k, v in res[key].items()}, f"({time.time() - t0:.0f}s)", flush=True)
        del emb, vs, ps
        if device.type == "mps":
            torch.mps.empty_cache()

    (out_dir / "coverage_pools.json").write_text(json.dumps(res, indent=2))
    print("saved", out_dir / "coverage_pools.json")


if __name__ == "__main__":
    main()
