"""Calibration of the reference ratio ensembles, with the spread of the individual members.

For each ensemble (test split; a shape-marginal ensemble is checked on its shape-marginal test split,
as in ``run_reference_ratio.py``):

  (a) SM ln s/b closure N/P = (HH MC) / (bkg MC x s/b) in bins of predicted ln s/b, merged so the
      background prediction has relative MC error <= --max-bkg-rel-err. Ensemble points with MC
      errors; each member (calibrated with the ensemble's map) binned in the same edges, shown as
      thin lines and a min-max band.
  (b) Sum rule sum_b w s_hat/b_hat / S(kl) vs kl, with its background MC error, for the ensemble and
      every member.
  (c) Member disagreement: std over members of ln s/b vs ensemble ln s/b (median, 16-84% band), on
      HH and background events; the vertical line marks the top of the MC-supported binning.

-> <out>/reference_calibration.png, reference_calibration.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pairs_bbtautau.config import PairsConfig, resolve_device
from pairs_bbtautau.data import build_splits, load_or_build_process_cache
from pairs_bbtautau.features import ShapePrior
from pairs_bbtautau.physics import hh_reweight_coefficients, shape_marginal_split
from pairs_bbtautau.reference_ratio import ReferenceRatioEnsemble, closure_table, merge_edges_for_mc_stat

KLS = np.array([-3.0, -1.0, 0.0, 1.0, 2.0, 2.4, 3.0, 5.0, 8.0])


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ensembles", nargs="+", type=Path,
                   default=[Path("outputs/reference_ratio_p3_nominal"), Path("outputs/reference_ratio_p3_marginal")])
    p.add_argument("--config-dir", type=Path, default=Path("outputs/mu15_lr3"))
    p.add_argument("--out", type=Path, default=Path("outputs/reference_calibration"))
    p.add_argument("--device", default="auto")
    p.add_argument("--max-bkg-rel-err", type=float, default=0.2)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    cfg = PairsConfig.load_json(args.config_dir / "checkpoints" / "config.json")
    cfg.data.input_features = "p3"
    # all ensembles must share one detector response (the splits are built once, to match it)
    resp = {str(ReferenceRatioEnsemble.load(p / "reference_ratio.pt").stats.response) for p in args.ensembles}
    if len(resp) != 1:
        raise SystemExit(f"ensembles use different detector responses: {resp}")
    cfg.data.detector_smearing = resp.pop() != "None"
    processes = load_or_build_process_cache(cfg.data)
    splits, _ = build_splits(processes, cfg.data)
    del processes
    test_nominal = splits["test"]
    for name in list(splits):
        if name != "test":
            del splits[name]
    args.out.mkdir(parents=True, exist_ok=True)
    edges0 = np.concatenate([[-30.0], np.arange(-8.0, 6.01, 0.5), [30.0]])

    fig, ax = plt.subplots(len(args.ensembles), 3, figsize=(18, 5.2 * len(args.ensembles)), squeeze=False)
    summary = {}
    for row, path in enumerate(args.ensembles):
        ens = ReferenceRatioEnsemble.load(path / "reference_ratio.pt", device)
        est, cal = ens.estimator, ens.calibration
        sp = ens.meta.get("shape_prior")
        te = test_nominal
        if sp is not None:  # same draw as run_reference_ratio.py (test is the third shifted split)
            prior = ShapePrior(sp["jes_sigma"], sp["tes_sigma"], sp["jer_sigma"]) if isinstance(sp, dict) else ShapePrior(*sp)
            te = shape_marginal_split(test_nominal, prior, seed=cfg.data.split_seed + 7919 * 3)
        bkgs = list(te.backgrounds)
        k_hh = float(ens.meta.get("hh_k_factor", cfg.data.hh_k_factor))
        lp_s = ens.member_log_probs(*ens.pool_features(te.processes[te.signal]), device)
        lp_b = np.concatenate([ens.member_log_probs(*ens.pool_features(te.processes[p]), device) for p in bkgs], axis=1)
        w_b = np.concatenate([te.processes[p].weights[:, 0] for p in bkgs])
        w_hh3 = te.processes[te.signal].weights * k_hh
        K = lp_s.shape[0]
        lf_s, lf_b = ens.combine(lp_s), ens.combine(lp_b)
        mf_s = [cal.apply(lp_s[k].astype(np.float64)) for k in range(K)]
        mf_b = [cal.apply(lp_b[k].astype(np.float64)) for k in range(K)]
        del lp_s, lp_b

        def w_sig(kl):
            return w_hh3 @ np.array(hh_reweight_coefficients(kl))

        # (a) SM closure
        vs, vb = est.log_s_over_b(lf_s), est.log_s_over_b(lf_b)
        thr = args.max_bkg_rel_err if args.max_bkg_rel_err > 0 else None
        edges = merge_edges_for_mc_stat(vb, w_b * np.exp(vb), edges0, thr)
        t = closure_table(vs, w_sig(1.0), vb, w_b * np.exp(vb), edges)
        tm = []
        for k in range(K):
            ms, mb = est.log_s_over_b(mf_s[k]), est.log_s_over_b(mf_b[k])
            tm.append(closure_table(ms, w_sig(1.0), mb, w_b * np.exp(mb), edges)["R"])
        tm = np.array(tm)
        x = 0.5 * (edges[1:] + edges[:-1])
        x[0], x[-1] = edges[1] - 0.25, edges[-2] + 0.25
        pull = (t["R"] - 1) / t["R_err"]
        a = ax[row, 0]
        a.fill_between(x, np.nanmin(tm, 0), np.nanmax(tm, 0), step="mid", color="C1", alpha=0.25, label=f"{K} members, min-max")
        for k in range(K):
            a.step(x, tm[k], where="mid", color="C1", lw=0.6, alpha=0.7)
        a.errorbar(x, t["R"], t["R_err"], fmt="o", color="k", ms=4, capsize=2,
                   label=f"ensemble (MC stat), $\\chi^2$/ndf {np.sum(pull**2):.0f}/{len(pull)}")
        a.axhline(1, color="grey", lw=0.8)
        for e in edges[1:-1]:
            a.axvline(e, color="grey", lw=0.3, ls=":")
        a.set(xlabel="predicted ln s/b (SM); first/last bins are overflow", ylabel="N / P",
              title=f"{path.name}: SM closure", ylim=(0.4, 1.8))
        a.legend(fontsize=8)

        # (b) sum rules
        def sum_rule(fb, kl):
            r = w_b * np.exp(est.log_s_over_b(fb, kl))
            S = est.signal_yield(kl)
            return r.sum() / S, np.sqrt((r**2).sum()) / S

        sr = np.array([sum_rule(lf_b, kl) for kl in KLS])
        srm = np.array([[sum_rule(mf_b[k], kl)[0] for kl in KLS] for k in range(K)])
        a = ax[row, 1]
        a.fill_between(KLS, srm.min(0), srm.max(0), color="C1", alpha=0.25, label="members, min-max")
        for k in range(K):
            a.plot(KLS, srm[k], color="C1", lw=0.6, alpha=0.7)
        a.errorbar(KLS, sr[:, 0], sr[:, 1], fmt="o-", color="k", ms=4, capsize=2, label="ensemble (bkg MC stat)")
        a.axhline(1, color="grey", lw=0.8)
        a.set(xlabel="$\\kappa_\\lambda$", ylabel="$\\sum_b w\\, \\hat s/\\hat b \\;/\\; S(\\kappa_\\lambda)$",
              title=f"{path.name}: sum rule", yscale="log", ylim=(0.8, 15))
        a.legend(fontsize=8)

        # (c) member disagreement
        a = ax[row, 2]
        e_sp = np.arange(-10.0, 4.01, 0.5)
        xc = 0.5 * (e_sp[1:] + e_sp[:-1])
        sp_out = {}
        for lab, lf, mf, col in (("HH", lf_s, mf_s, "C0"), ("background", lf_b, mf_b, "C2")):
            c = est.log_s_over_b(lf)
            sd = np.stack([est.log_s_over_b(m) for m in mf]).std(axis=0)
            idx = np.digitize(c, e_sp)
            q = np.full((3, len(xc)), np.nan)
            for i in range(1, len(e_sp)):
                m = idx == i
                if m.sum() >= 20:
                    q[:, i - 1] = np.quantile(sd[m], [0.16, 0.5, 0.84])
            a.fill_between(xc, q[0], q[2], color=col, alpha=0.2)
            a.plot(xc, q[1], "o-", color=col, ms=3, label=f"{lab} events: median, 16-84%")
            sp_out[lab] = q[1].tolist()
        a.axvline(edges[-2], color="k", ls="--", lw=0.8, label="top of MC-supported binning")
        a.set(xlabel="ensemble ln s/b (SM)", ylabel="std over members of ln s/b", title=f"{path.name}: member disagreement", ylim=(0, None))
        a.legend(fontsize=8)

        summary[path.name] = {
            "edges": edges.tolist(), "R": t["R"].tolist(), "R_err": t["R_err"].tolist(), "R_members": tm.tolist(),
            "chi2": float(np.sum(pull**2)), "ndf": int(len(pull)),
            "kls": KLS.tolist(), "sum_rule": sr[:, 0].tolist(), "sum_rule_mc_err": sr[:, 1].tolist(),
            "sum_rule_members": srm.tolist(), "spread_x": xc.tolist(), "spread_median": sp_out,
        }
        print(f"[{path.name}] SM chi2/ndf {np.sum(pull**2):.1f}/{len(pull)}; R={np.round(t['R'], 3).tolist()}", flush=True)
        print(f"[{path.name}] member R range per bin: {np.round(np.nanmax(tm, 0) - np.nanmin(tm, 0), 3).tolist()}", flush=True)
        print(f"[{path.name}] sum rule: {dict(zip(KLS.tolist(), np.round(sr, 3).tolist()))}", flush=True)
        print(f"[{path.name}] sum rule members min/max: {np.round(srm.min(0), 3).tolist()} / {np.round(srm.max(0), 3).tolist()}", flush=True)
        del ens, mf_s, mf_b
    fig.tight_layout()
    fig.savefig(args.out / "reference_calibration.png", dpi=110)
    (args.out / "reference_calibration.json").write_text(json.dumps(summary, indent=1))
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
