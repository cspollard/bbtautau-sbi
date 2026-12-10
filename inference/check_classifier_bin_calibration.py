"""Per-bin calibration of the nominal-only classifier score, at the SM and away from it.

For the binned baseline (ln(1 + (S/B) p_s/p_b), 8 effective bins) compare, bin by bin, the actual signal fraction
s/(s+b) from the MC templates with the fraction implied by the score (weighted mean of r/(1+r), r = exp(u) - 1,
over all events in the bin). Settings: SM nominal; kl = 3 and kl = -2 (nominal backgrounds); SM with ttbar x1.3
and with DYbb x1.3. Uses the train_s3 pool (the pool that fills the binned-fit templates), not the test pool,
so the top bin has poor background MC statistics.
This diagnoses OPTIMALITY, not validity: the binned fit recomputes templates under each (kl, nuisance)
hypothesis, so its expected counts are right regardless; what an SM-trained score loses away from the SM is the
ordering information (actual/implied varies strongly across bins at kl = -2).

Requires: <output-dir>/checkpoints/config.json and the cached MC processes; trains the legacy NominalClassifier
in-process (~60 s, seed 321).
Output: <output-dir>/classifier_bin_calibration/calibration.json  (per setting: actual, implied and ratio per bin)
Runtime ~1.5 min on MPS.

Example: cd inference && uv run python check_classifier_bin_calibration.py --device mps --output-dir outputs/mu15_lr3
Finding: findings/2026-12-09-kl-belt-intervals.md ("Added checks")
"""
from __future__ import annotations

import argparse, json
from pathlib import Path

import numpy as np

from pairs_bbtautau.benchmarks import BinnedClassifierNuisanceModel, get_nominal_scorer
from pairs_bbtautau.config import PairsConfig, resolve_device, seed_everything
from pairs_bbtautau.data import build_splits, load_or_build_process_cache
from pairs_bbtautau.physics import ProcessSampler, StatOnlyNuisanceModel, hh_reweight_coefficients

SETTINGS = [(1.0, {}, "SM nominal"), (3.0, {}, "kl=3 nominal"), (-2.0, {}, "kl=-2 nominal"),
            (1.0, {"top": 1.3}, "SM ttbar+30%"), (1.0, {"DYbb": 1.3}, "SM DYbb+30%")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, default=Path("outputs/mu15_lr3"))
    ap.add_argument("--seed", type=int, default=321)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    seed_everything(a.seed)
    device = resolve_device(a.device)
    cfg = PairsConfig.load_json(a.output_dir / "checkpoints" / "config.json")
    splits, fstats = build_splits(load_or_build_process_cache(cfg.data), cfg.data)
    clf, _ = get_nominal_scorer(None, splits["train_s1"], splits["val"], cfg.model, device,
                                hh_k_factor=cfg.data.hh_k_factor, epochs=30, batches_per_epoch=150, patience=10, seed=a.seed)
    tmpl = ProcessSampler(splits["train_s3"], StatOnlyNuisanceModel(), hh_k_factor=cfg.data.hh_k_factor, feature_stats=fstats)
    b = BinnedClassifierNuisanceModel(clf, tmpl, fstats, StatOnlyNuisanceModel(), device, n_nuis_samples=1,
                                      n_bins=25, min_sb_per_bin=0.5, max_bkg_mc_rel_err=0.2, seed=a.seed)
    sp, procs, sig, edges = splits["train_s3"], list(tmpl.backgrounds), tmpl.signal, b.bin_edges
    u = {p: b.transform_scores(clf.score_pool(sp.processes[p], device)) for p in procs + [sig]}
    out, res = a.output_dir / "classifier_bin_calibration", {}
    out.mkdir(exist_ok=True)
    nb = len(edges) - 1
    for kl, psi, label in SETTINGS:
        ws = tmpl.hh_weights @ np.stack(hh_reweight_coefficients(np.array([kl])), axis=-1)[0]
        wb = {p: sp.processes[p].weights[:, 0] * psi.get(p, 1.0) for p in procs}
        S = np.histogram(u[sig], bins=edges, weights=ws)[0]
        B = sum(np.histogram(u[p], bins=edges, weights=wb[p])[0] for p in procs)
        num, den = np.zeros(nb), np.zeros(nb)
        for arr, w in [(u[sig], ws)] + [(u[p], wb[p]) for p in procs]:
            idx = np.clip(np.digitize(arr, edges) - 1, 0, nb - 1)
            r = np.expm1(arr)
            num += np.bincount(idx, weights=w * (r / (1 + r)), minlength=nb)
            den += np.bincount(idx, weights=w, minlength=nb)
        actual, implied = S / (S + B), num / den
        res[label] = {"actual": actual.tolist(), "implied": implied.tolist(), "ratio": (actual / np.maximum(implied, 1e-12)).tolist()}
        print(f"{label:16s} actual/implied per bin: {np.round(res[label]['ratio'], 2)}")
    (out / "calibration.json").write_text(json.dumps({"n_bins": nb, "settings": res}, indent=2))


if __name__ == "__main__":
    main()
