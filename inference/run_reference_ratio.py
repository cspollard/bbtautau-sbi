"""Train, calibrate and validate the reference per-event density-ratio ensemble.

The ensemble (``pairs_bbtautau.reference_ratio``) is the per-event baseline PAIRS is compared
against: calibrated estimates of ln s/b(x; kl, psi) and ln(1 + mu s/b)(x; kl, psi) at any kl and
background rates psi. See ``REFERENCE_RATIO.md`` for the method and how to use it.

Steps (each resumes from what is already in ``--out-dir``):
  1. train ``--n-members`` seeds on train_s1 (early stopping on val) -> members/member_<k>.pt
  2. score train_s3, val and test; fit the calibration maps (none, temp_bias, matrix) on train_s3,
     choose the one with the lowest val cross-entropy -> reference_ratio.pt
  3. validate on test against the legacy single binary ``NominalClassifier`` (same settings as the
     comparison scripts):
       - cross-entropy of every member, the ensemble and each calibration;
       - ratio closure R = N/P in bins of the predicted ln s/b, for the SM and kl in KL_CHECK, and in
         bins of the predicted per-class ratio for every class (``closure_table``);
       - closure of the m_bbtt and m_bb spectra: HH MC against background MC reweighted by s/b;
       - sum rules int b (s/b) = S and int b (Y_c f_c/b) = Y_c;
       - ensemble spread of ln s/b (members calibrated with the same map) as a function of ln s/b;
       - discriminating power: Gaussian-limit Z of the linear statistic sum_i ln(1 + s/b(x_i)) at each
         kl, with the kl-matched reference, the SM reference and the legacy score (Poisson-bootstrap
         MC errors).
     -> validation.json, validation.png

Example
  cd inference && uv run python run_reference_ratio.py --device mps --config-dir outputs/mu15_lr3 \
      --out-dir outputs/reference_ratio
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from pairs_bbtautau.benchmarks import train_nominal_classifier
from pairs_bbtautau.config import PairsConfig, resolve_device, seed_everything
from pairs_bbtautau.data import build_splits, load_or_build_process_cache
from pairs_bbtautau.features import ShapePrior
from pairs_bbtautau.physics import shape_marginal_split
from pairs_bbtautau.physics import hh_reweight_coefficients
from pairs_bbtautau.reference_ratio import (
    MulticlassRatioNet,
    RatioEstimator,
    ReferenceRatioEnsemble,
    class_names,
    class_yields,
    closure_table,
    merge_edges_for_mc_stat,
    fit_calibration,
    linear_statistic_z,
    pool_targets,
    train_ratio_member,
    weighted_cross_entropy,
)

KL_CHECK = [-3.0, 0.0, 1.0, 2.0, 2.4, 5.0, 8.0]
CAL_MODES = ["none", "temp_bias", "matrix"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config-dir", type=Path, default=Path("outputs/mu15_lr3"), help="Run whose checkpoints/config.json sets data and model config.")
    p.add_argument("--out-dir", type=Path, default=Path("outputs/reference_ratio"))
    p.add_argument("--device", default="auto")
    p.add_argument("--n-members", type=int, default=5)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batches", type=int, default=200, help="Batches per epoch.")
    p.add_argument("--batch-size", type=int, default=1050)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--max-minutes", type=float, default=None, help="Wall-clock cap per member.")
    p.add_argument("--no-augment", action="store_true", help="Disable the exact phi-rotation / eta-flip augmentation.")
    p.add_argument("--shape-marginal", action="store_true",
                   help="Train on the JES/TES/JER prior-marginal densities (config nuisance sigmas): fresh prior shifts "
                        "per training event; val/train_s3/test events each shifted by one fixed prior draw.")
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--steps", default="train,calibrate,validate")
    p.add_argument("--n-boot", type=int, default=100)
    p.add_argument("--closure-max-bkg-rel-err", type=float, default=0.2,
                   help="Merge closure bins until the reweighted background prediction has relative MC error <= this (<= 0: no merging).")
    p.add_argument("--detector-smearing", action="store_true",
                   help="Smear every event once with the fixed features.DetectorResponse (visible jet / tau-jet momentum "
                        "resolution) before splitting; recorded in the ensemble's featurizer.")
    p.add_argument("--input-features", default="p3", choices=["p3", "legacy"],
                   help="p3: per-jet tag bits + whitened (px, py, pz), per-event (m_bbtt, m_bb, m_tt) only. legacy: the old engineered features.")
    return p.parse_args()


def _concat(d: dict[str, np.ndarray], order: list[str], axis: int = 0) -> np.ndarray:
    return np.concatenate([d[p] for p in order], axis=axis)


def main() -> None:
    args = parse_args()
    t_start = time.time()
    seed_everything(args.seed)
    device = resolve_device(args.device)
    cfg = PairsConfig.load_json(args.config_dir / "checkpoints" / "config.json")
    cfg.data.input_features = args.input_features
    cfg.data.detector_smearing = args.detector_smearing
    out = args.out_dir
    (out / "members").mkdir(parents=True, exist_ok=True)
    steps = set(args.steps.split(","))
    log_f = open(out / "run.log", "a")

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    processes = load_or_build_process_cache(cfg.data)
    splits, fstats = build_splits(processes, cfg.data)
    del processes
    shape_prior = None
    if args.shape_marginal:
        shape_prior = ShapePrior(cfg.nuisance.jes_sigma, cfg.nuisance.tes_sigma, cfg.nuisance.jer_sigma)
        for i, name in enumerate(("val", "train_s3", "test")):
            splits[name] = shape_marginal_split(splits[name], shape_prior, seed=cfg.data.split_seed + 7919 * (i + 1))
        log(f"[ref] shape-marginal densities: {shape_prior}; val/train_s3/test shifted by one prior draw per event")
    tr = splits["train_s1"]
    classes = class_names(tr)
    hh_y, bkg_y = class_yields(tr, cfg.data.hh_k_factor)
    kl_prior = (float(cfg.prior.kl_min), float(cfg.prior.kl_max))
    est = RatioEstimator(classes, hh_y, bkg_y, kl_prior=kl_prior, log_sigmas=dict(cfg.nuisance.log_sigmas))
    log(f"[ref] detector response: {fstats.response}")
    log(f"[ref] input features: {fstats.mode}; kl prior U{kl_prior}; rate prior log-sigmas {cfg.nuisance.log_sigmas}")
    jdim, edim = fstats.jet_dim, fstats.evt_dim
    log(f"[ref] classes={classes} hh_yields={np.round(hh_y, 3).tolist()} bkg_yields={ {k: round(v, 2) for k, v in bkg_y.items()} }")
    log(f"[ref] model cfg: {cfg.model}")

    # ---- 1. members ---------------------------------------------------------------------------------------
    members: list[MulticlassRatioNet] = []
    hists = []
    for k in range(args.n_members):
        path = out / "members" / f"member_{k}.pt"
        if path.exists():
            d = torch.load(path, map_location="cpu", weights_only=False)
            net = MulticlassRatioNet(jdim, edim, cfg.model, len(classes))
            net.load_state_dict(d["state"])
            hists.append(d["hist"])
        elif "train" in steps:
            t0 = time.time()
            log(f"[ref] training member {k} (seed {args.seed + k})")
            net, h = train_ratio_member(
                tr, splits["val"], cfg.model, device, epochs=args.epochs, batches_per_epoch=args.batches,
                batch_size=args.batch_size, lr=args.lr, weight_decay=args.weight_decay, patience=args.patience, seed=args.seed + k,
                augment=not args.no_augment, shape_prior=shape_prior,
                max_seconds=None if args.max_minutes is None else 60 * args.max_minutes, log=log,
            )
            h["seconds"] = time.time() - t0
            torch.save({"state": {a: b.cpu() for a, b in net.state_dict().items()}, "hist": h}, path)
            log(f"[ref] member {k}: best val CE {h['best_val']:.5f} after {h['epochs_run']} epochs, {h['seconds']:.0f}s")
            hists.append(h)
        else:
            continue
        members.append(net.to(device).eval())
    if not members:
        log("[ref] no members; stopping")
        return
    ens = ReferenceRatioEnsemble(cfg.model, jdim, edim, est, members, calibration=None, stats=fstats)  # type: ignore[arg-type]

    # ---- 2. calibration ------------------------------------------------------------------------------------
    if not ({"calibrate", "validate"} & steps):
        return
    t0 = time.time()
    scored = {name: ens.score_split(splits[name], device) for name in ("train_s3", "val", "test")}
    targets = {name: pool_targets(splits[name]) for name in ("train_s3", "val", "test")}
    order = list(tr.processes)
    log(f"[ref] scored train_s3/val/test with {len(members)} members in {time.time() - t0:.0f}s")

    def stacked(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        lp = _concat(scored[name], order, axis=1)  # (K, n, C)
        y = np.concatenate([targets[name][p][1] for p in order])
        u = np.concatenate([targets[name][p][0] for p in order])
        return lp, lp.astype(np.float64).mean(axis=0), y, u

    lp_cal_m, lp_cal, y_cal, u_cal = stacked("train_s3")
    lp_val_m, lp_val, y_val, u_val = stacked("val")
    lp_te_m, lp_te, y_te, u_te = stacked("test")
    cals = {m: fit_calibration(lp_cal, y_cal, u_cal, m) for m in CAL_MODES}
    ce = {
        "members_test": [weighted_cross_entropy(lp_te_m[k].astype(np.float64), y_te, u_te) for k in range(len(members))],
        **{f"{split}/{m}": weighted_cross_entropy(c.apply(lp), y, u) for m, c in cals.items()
           for split, lp, y, u in (("calib", lp_cal, y_cal, u_cal), ("val", lp_val, y_val, u_val), ("test", lp_te, y_te, u_te))},
    }
    best_mode = min(CAL_MODES, key=lambda m: ce[f"val/{m}"])
    ens.calibration = cals[best_mode]
    ens.meta = {"config_dir": str(args.config_dir), "n_members": len(members), "calibration_mode": best_mode,
                "train_split": "train_s1", "augment": not args.no_augment,
                "shape_prior": None if shape_prior is None else shape_prior.to_dict(), "weight_decay": args.weight_decay, "early_stop_split": "val", "calib_split": "train_s3", "hh_k_factor": cfg.data.hh_k_factor,
                "input_features": fstats.mode,
                "detector_response": None if fstats.response is None else fstats.response.to_dict(), "kl_prior": list(kl_prior), "log_sigmas": dict(cfg.nuisance.log_sigmas),
                "seeds": [args.seed + k for k in range(len(members))]}
    ens.save(out / "reference_ratio.pt")
    log(f"[ref] calibration: chosen {best_mode}; T={1 / cals['temp_bias'].A[0, 0]:.4f} b={np.round(cals['temp_bias'].b, 4).tolist()}")
    for key, v in ce.items():
        log(f"[ref]   CE {key}: {np.round(v, 5).tolist() if isinstance(v, list) else round(v, 5)}")
    del lp_cal_m, lp_cal, y_cal, u_cal, lp_val_m, lp_val, scored["train_s3"], scored["val"]
    if "validate" not in steps:
        return

    # ---- 3. validation on test -----------------------------------------------------------------------------
    te = splits["test"]
    t0 = time.time()
    legacy = train_nominal_classifier(tr, splits["val"], cfg.model, device, hh_k_factor=cfg.data.hh_k_factor,
                                      epochs=30, batches_per_epoch=150, patience=10, seed=321)
    log(f"[ref] legacy NominalClassifier trained in {time.time() - t0:.0f}s")
    S1, B0 = est.signal_yield(1.0), est.background_yield()
    bkgs = list(te.backgrounds)
    logf = {p: ens.combine(scored["test"][p]) for p in order}
    logf_raw = {p: ens.combine(scored["test"][p], calibrated=False) for p in order}
    leg_lsb = {p: legacy.score_pool(pool, device).astype(np.float64) + math.log(S1 / B0)
               for p, pool in te.processes.items()}
    w_b = np.concatenate([te.processes[p].weights[:, 0] for p in bkgs])
    w_hh3 = te.processes[te.signal].weights * cfg.data.hh_k_factor
    lf_b, lf_s = _concat(logf, bkgs), logf[te.signal]
    lfr_b, lfr_s = _concat(logf_raw, bkgs), logf_raw[te.signal]
    res: dict = {"classes": list(classes), "calibration_mode": best_mode, "cross_entropy": ce,
                 "temp_bias": {"T": float(1 / cals["temp_bias"].A[0, 0]), "b": cals["temp_bias"].b.tolist()},
                 "members": [{"best_val": h["best_val"], "epochs_run": h["epochs_run"], "seconds": h.get("seconds")} for h in hists]}

    def w_sig(kl: float) -> np.ndarray:
        return w_hh3 @ np.array(hh_reweight_coefficients(kl))

    edges_lsb = np.concatenate([[-30.0], np.arange(-8.0, 6.01, 0.5), [30.0]])

    def closure(v_s, v_b, ws, r_b, edges=edges_lsb) -> dict:
        thr = args.closure_max_bkg_rel_err if args.closure_max_bkg_rel_err > 0 else None
        edges = merge_edges_for_mc_stat(v_b, w_b * r_b, edges, thr)
        t = closure_table(v_s, ws, v_b, w_b * r_b, edges)
        pull = (t["R"] - 1) / t["R_err"]
        ok = np.isfinite(pull) & (t["N"] > 0)
        return {"edges": edges.tolist(), **{k: v.tolist() for k, v in t.items()},
                "chi2": float(np.sum(pull[ok] ** 2)), "ndf": int(ok.sum()),
                "N_over_P_total": float(t["N"].sum() / t["P"].sum())}

    # SM ln s/b closure: reference calibrated, uncalibrated, legacy
    v = {"ref": (est.log_s_over_b(lf_s), est.log_s_over_b(lf_b)),
         "ref_uncal": (est.log_s_over_b(lfr_s), est.log_s_over_b(lfr_b)),
         "legacy": (leg_lsb[te.signal], _concat(leg_lsb, bkgs))}
    res["closure_sm"] = {k: closure(vs, vb, w_sig(1.0), np.exp(vb)) for k, (vs, vb) in v.items()}
    res["closure_kl"] = {}
    for kl in KL_CHECK:
        vs, vb = est.log_s_over_b(lf_s, kl), est.log_s_over_b(lf_b, kl)
        res["closure_kl"][f"{kl:g}"] = closure(vs, vb, w_sig(kl), np.exp(vb))
    # prior-marginal estimators: s averaged over the kl prior, b over the rate prior (expected densities).
    # MC check: HH weights averaged over the kl prior, background weights times E[psi_p].
    c_prior = est.kl_coefficients("prior")
    w_sig_prior = w_hh3 @ c_prior
    epsi = dict(zip(est.backgrounds, est._psi_vec("prior")))
    psi_b = np.concatenate([np.full(len(te.processes[p].weights), epsi[p]) for p in bkgs])
    res["prior_means"] = {"kl_coefficients": c_prior.tolist(), "psi": epsi,
                          "S_prior": est.signal_yield("prior"), "B_prior": est.background_yield("prior")}
    res["closure_marginal"] = {}
    for kl_key, psi_key in (("prior", None), (1.0, "prior"), ("prior", "prior")):
        vs, vb = est.log_s_over_b(lf_s, kl_key, psi_key), est.log_s_over_b(lf_b, kl_key, psi_key)
        ws = w_sig_prior if kl_key == "prior" else w_sig(kl_key)
        rb = np.exp(vb) * (psi_b if psi_key == "prior" else 1.0)
        res["closure_marginal"][f"kl={kl_key}/psi={psi_key or 'nominal'}"] = closure(vs, vb, ws, rb)
    # per-class closure, in quantile bins of the predicted class ratio on the class's own events
    lcb_b = est.log_class_over_bkg(lf_b)
    res["closure_class"] = {}
    for c, name in enumerate(classes):
        if c < 3:
            vs, ws = est.log_class_over_bkg(lf_s)[:, c], w_hh3[:, c]
        else:
            pool = te.processes[name]
            vs, ws = est.log_class_over_bkg(logf[name])[:, c], pool.weights[:, 0]
        edges = np.unique(np.quantile(vs, np.linspace(0, 1, 21), weights=np.maximum(ws, 0), method="inverted_cdf"))
        edges[0], edges[-1] = -60.0, 60.0
        res["closure_class"][name] = closure(vs, lcb_b[:, c], ws, np.exp(lcb_b[:, c]), edges)
    # spectra closure (SM)
    mm_s = te.processes[te.signal].masses[:, :2].T
    mm_b = np.concatenate([te.processes[p].masses[:, :2] for p in bkgs]).T
    res["closure_spectra"] = {}
    for i, (name, edges) in enumerate((("m_bbtt", np.linspace(200, 1200, 21)), ("m_bb", np.linspace(0, 300, 21)))):
        res["closure_spectra"][name] = {k: closure(mm_s[i], mm_b[i], w_sig(1.0), np.exp(vb), edges) for k, (vs, vb) in v.items() if k != "ref_uncal"}
    # sum rules
    res["sum_rules"] = {
        "s_over_b": {f"{kl:g}": float(w_b @ np.exp(est.log_s_over_b(lf_b, kl)) / est.signal_yield(kl)) for kl in KL_CHECK},
        "class": {name: float(w_b @ np.exp(lcb_b[:, c]) / (hh_y[c] if c < 3 else bkg_y[name])) for c, name in enumerate(classes)},
        "legacy_s_over_b_sm": float(w_b @ np.exp(_concat(leg_lsb, bkgs)) / S1),
        "s_over_b_marginal": float((w_b * psi_b) @ np.exp(est.log_s_over_b(lf_b, "prior", "prior")) / est.signal_yield("prior")),
    }
    # ensemble spread (members calibrated with the same map)
    mem_s = np.stack([est.log_s_over_b(ens.calibration.apply(scored["test"][te.signal][k].astype(np.float64))) for k in range(len(members))])
    spread = mem_s.std(axis=0)
    centre = est.log_s_over_b(lf_s)
    e_sp = np.arange(-8.0, 6.01, 1.0)
    idx = np.digitize(centre, e_sp)
    res["spread"] = {"edges": e_sp.tolist(), "median_std": [float(np.median(spread[idx == i])) if np.any(idx == i) else None for i in range(1, len(e_sp))]}
    # power: linear statistic Z, Poisson bootstrap over MC events
    rng = np.random.default_rng(args.seed + 99)
    g = {}
    for kl in KL_CHECK:
        g[f"ref_kl/{kl:g}"] = (np.logaddexp(0, est.log_s_over_b(lf_s, kl)), np.logaddexp(0, est.log_s_over_b(lf_b, kl)), kl)
        g[f"ref_sm/{kl:g}"] = (np.logaddexp(0, v["ref"][0]), np.logaddexp(0, v["ref"][1]), kl)
        g[f"legacy/{kl:g}"] = (np.logaddexp(0, v["legacy"][0]), np.logaddexp(0, v["legacy"][1]), kl)
        g[f"ref_marg/{kl:g}"] = (np.logaddexp(0, est.log_s_over_b(lf_s, "prior", "prior")), np.logaddexp(0, est.log_s_over_b(lf_b, "prior", "prior")), kl)
    for k in range(len(members)):
        ms = est.log_s_over_b(ens.calibration.apply(scored["test"][te.signal][k].astype(np.float64)))
        mb = est.log_s_over_b(ens.calibration.apply(_concat({p: scored["test"][p][k] for p in bkgs}, bkgs).astype(np.float64)))
        g[f"member{k}/1"] = (np.logaddexp(0, ms), np.logaddexp(0, mb), 1.0)
    z = {key: linear_statistic_z(gs, w_sig(kl), gb, w_b) for key, (gs, gb, kl) in g.items()}
    boots = {key: [] for key in g}
    for _ in range(args.n_boot):
        ps, pb = rng.poisson(1.0, size=len(lf_s)), rng.poisson(1.0, size=len(w_b))
        for key, (gs, gb, kl) in g.items():
            boots[key].append(linear_statistic_z(gs, w_sig(kl) * ps, gb, w_b * pb))
    res["z_linear"] = {key: {"z": z[key], "mc_err": float(np.std(boots[key]))} for key in g}
    res["z_linear_diff_ref_minus_legacy"] = {
        f"{kl:g}": {"diff": z[f"ref_kl/{kl:g}"] - z[f"legacy/{kl:g}"],
                    "mc_err": float(np.std(np.array(boots[f"ref_kl/{kl:g}"]) - np.array(boots[f"legacy/{kl:g}"])))} for kl in KL_CHECK}
    res["seconds_total"] = time.time() - t_start
    (out / "validation.json").write_text(json.dumps(res, indent=1))
    log(f"[ref] sum rules: {json.dumps(res['sum_rules'])}")
    for k in ("ref", "ref_uncal", "legacy"):
        c = res["closure_sm"][k]
        log(f"[ref] SM closure {k}: chi2/ndf={c['chi2']:.1f}/{c['ndf']}  R by bin={np.round(c['R'], 3).tolist()}")
    for k, c in res["closure_marginal"].items():
        log(f"[ref] marginal closure {k}: chi2/ndf={c['chi2']:.1f}/{c['ndf']}  N/P total={c['N_over_P_total']:.4f}")
    for kl in KL_CHECK:
        log(f"[ref] Z_lin kl={kl:g}: ref(kl) {z[f'ref_kl/{kl:g}']:.3f}  ref(SM) {z[f'ref_sm/{kl:g}']:.3f}  ref(marg) {z[f'ref_marg/{kl:g}']:.3f}  legacy {z[f'legacy/{kl:g}']:.3f}"
            f"  diff {res['z_linear_diff_ref_minus_legacy'][f'{kl:g}']['diff']:+.3f}+-{res['z_linear_diff_ref_minus_legacy'][f'{kl:g}']['mc_err']:.3f}")
    log(f"[ref] Z_lin members at SM: {[round(z[f'member{k}/1'], 3) for k in range(len(members))]}")
    plot(res, out / "validation.png")
    log(f"[ref] done in {time.time() - t_start:.0f}s")


def plot(res: dict, path: Path) -> None:
    fig, ax = plt.subplots(2, 4, figsize=(22, 10))

    def centres(edges):
        e = np.array(edges, dtype=float)
        c = 0.5 * (e[1:] + e[:-1])
        c[0], c[-1] = e[1] - 0.25, e[-2] + 0.25
        return c

    def rplot(a, c, lab, off=0.0, **kw):
        x = centres(c["edges"]) + off
        r, e = np.array(c["R"], dtype=float), np.array(c["R_err"], dtype=float)
        ok = np.isfinite(r) & np.isfinite(e) & (np.array(c["N"]) > 0)
        a.errorbar(x[ok], r[ok], e[ok], fmt="o", ms=3, capsize=2, label=f"{lab} ($\\chi^2$/ndf {c['chi2']:.0f}/{c['ndf']})", **kw)

    a = ax[0, 0]
    for i, k in enumerate(("legacy", "ref_uncal", "ref")):
        rplot(a, res["closure_sm"][k], k, off=0.08 * (i - 1))
    a.axhline(1, color="k", lw=0.8)
    a.set(xlabel="predicted ln s/b (SM)", ylabel="N / P = (HH MC) / (bkg MC x s/b)", title="SM ln s/b closure", ylim=(0, 2.5))
    a.legend(fontsize=8)
    a = ax[0, 1]
    for i, (kl, c) in enumerate(res["closure_kl"].items()):
        rplot(a, c, f"kl={kl}", off=0.05 * (i - 3))
    a.axhline(1, color="k", lw=0.8)
    a.set(xlabel="predicted ln s/b(kl)", ylabel="N / P", title="reference closure vs kl", ylim=(0, 2.5))
    a.legend(fontsize=7)
    a = ax[0, 2]
    for name, c in res["closure_class"].items():
        r, e = np.array(c["R"], dtype=float), np.array(c["R_err"], dtype=float)
        a.errorbar(np.arange(len(r)) / max(len(r) - 1, 1), r, e, fmt="o-", ms=3, capsize=2, lw=0.8, label=f"{name} ($\\chi^2$ {c['chi2']:.0f}/{c['ndf']})")
    a.axhline(1, color="k", lw=0.8)
    a.set(xlabel="quantile of predicted ln(Y_c f_c / b) on class-c events", ylabel="N / P", title="per-class closure", ylim=(0.5, 1.5))
    a.legend(fontsize=7)
    for j, name in enumerate(("m_bbtt", "m_bb")):
        a = ax[1, j]
        for i, (k, c) in enumerate(res["closure_spectra"][name].items()):
            e = np.array(c["edges"])
            x = 0.5 * (e[1:] + e[:-1]) + (i - 0.5) * 0.15 * (e[1] - e[0])
            a.errorbar(x, c["R"], c["R_err"], fmt="o", ms=3, capsize=2, label=f"{k} ($\\chi^2$ {c['chi2']:.0f}/{c['ndf']})")
        a.axhline(1, color="k", lw=0.8)
        a.set(xlabel=f"{name} [GeV]", ylabel="HH MC / (bkg MC x s/b)", title=f"{name} spectrum closure (SM)", ylim=(0.5, 1.5))
        a.legend(fontsize=8)
    a = ax[1, 2]
    kls = [float(k) for k in res["closure_kl"]]
    for key, lab in (("ref_kl", "reference, kl-matched"), ("ref_sm", "reference, SM s/b"), ("ref_marg", "reference, prior-marginal"), ("legacy", "legacy binary")):
        zz = [res["z_linear"][f"{key}/{k:g}"]["z"] for k in kls]
        ee = [res["z_linear"][f"{key}/{k:g}"]["mc_err"] for k in kls]
        a.errorbar(kls, zz, ee, fmt="o-", ms=4, capsize=2, label=lab)
    a.set(xlabel="true kl (mu = 1)", ylabel="Z of sum_i ln(1+s/b)", title="linear-statistic power (test MC)")
    a.legend(fontsize=8)
    a = ax[0, 3]
    for i, (k, c) in enumerate(res["closure_marginal"].items()):
        rplot(a, c, k, off=0.08 * (i - 1))
    a.axhline(1, color="k", lw=0.8)
    a.set(xlabel="predicted marginal ln s/b", ylabel="N / P", title="prior-marginal closure (kl and/or rates)", ylim=(0, 2.5))
    a.legend(fontsize=7)
    a = ax[1, 3]
    e = np.array(res["spread"]["edges"])
    sp = np.array([np.nan if v is None else v for v in res["spread"]["median_std"]], dtype=float)
    a.plot(0.5 * (e[1:] + e[:-1]), sp, "o-")
    a.set(xlabel="ensemble ln s/b (SM)", ylabel="median member std of ln s/b", title="ensemble spread")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
