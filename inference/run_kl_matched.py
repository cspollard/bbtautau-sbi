"""Coverage-matched kl interval lengths: PAIRS vs profiled and marginalised binned fits.

Plan item 3 of findings/PAIRSvsClassifier.md. Same statistics and toys as run_kl_profile_sup.py (pairs: HPD level of the
flow posterior; marg: nuisance-marginalised template likelihood; prof: profile likelihood ratio, rate nuisances
profiled), but with a fine grid of belt levels instead of only 0.68 / 0.95. For each statistic and each nuisance setting
(nominal rates with a belt calibrated at nominal; "prior": rates drawn from their prior with a belt calibrated on the
prior-predictive toys) the validation coverage (mean over true kl in -3..3, VAL pool) and the mean interval length are
tabulated against the belt level, and the length is interpolated at the level where the mean coverage equals 0.68 / 0.95.
Because PAIRS covers slightly below nominal on the VAL pool, this removes the advantage of under-coverage from the length
comparison. Works on any PAIRS run directory (e.g. a replicate trained with another split seed); the baseline classifier
is loaded from / trained into <output-dir>/kl_baseline_seeds (long recipe, seed --clf-seed).

Requires: <output-dir>/checkpoints/{config.json, stage3_best.pt}.
Outputs (<output-dir>/kl_matched/): kl_matched.json (--clf-seed 1) or kl_matched_s<seed>.json.
Example: cd inference && uv run python run_kl_matched.py --device mps --output-dir outputs/mu15_lr3 > outputs/mu15_lr3/kl_matched.log
Finding: findings/PAIRSvsClassifier.md
"""
from __future__ import annotations

import argparse, copy, json, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import run_z0_map as zm
from run_kl_baseline_seeds import get_classifier
from run_kl_belt import hpd_level
from pairs_bbtautau.benchmarks import BinnedClassifierNuisanceModel, make_theta_grid, sample_full_test_sets
from pairs_bbtautau.config import PairsConfig, resolve_device
from pairs_bbtautau.data import build_splits, load_or_build_process_cache
from pairs_bbtautau.physics import ProcessSampler, StatOnlyNuisanceModel, UniformPrior2D, build_nuisance_model, hh_reweight_coefficients
from pairs_bbtautau.profile_fit import bb_tau, emit_template_figure, profile_loglik
from pairs_bbtautau.stages import _embed_split, load_checkpoint
from run_binned_classifier import _pairs_logpost_grid
from run_z0_comparison import counts_for, per_set_sums

LEVELS = tuple(np.round(np.arange(0.50, 0.995, 0.01), 2))
TARGETS = (0.68, 0.95)
KL_TRUE = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
METHODS = ["pairs", "marg", "prof"]
AS = (-1, 0, 1)


class _BootSource:
    """EventSource wrapper: draws events with probability prop. to w_i * m_i, m_i ~ Poisson(1) per MC event
    (one realisation per call of ``new_realisation``), i.e. a Poisson bootstrap of the toy pool = template MC-stat
    fluctuation of the truth, identical for every test statistic."""

    def __init__(self, src):
        self.src = src
        self.mult: dict[str, np.ndarray] = {}
        self._cdf: dict = {}

    def __getattr__(self, name):
        return getattr(self.src, name)

    def new_realisation(self, rng):
        self.mult = {p: rng.poisson(1.0, size=self.src.num_events(p)).astype(np.float32) for p in [self.src.signal, *self.src.backgrounds]}
        self._cdf = {}

    def draw_indices(self, proc, n, rng, kl=1.0, weights=None):
        n_ev = self.src.num_events(proc)
        if n <= 0:
            return np.empty(0, dtype=np.int64)
        key = (proc, round(float(kl), 6) if proc == self.src.signal else None)
        if weights is not None or key not in self._cdf:
            w = (self.src.weights(proc, kl) if weights is None else np.maximum(np.asarray(weights, np.float64), 0.0)) * self.mult[proc]
            cdf = None if w.sum() <= 0.0 else np.cumsum(w) / w.sum()
            if weights is not None:
                return rng.integers(0, n_ev, size=n, dtype=np.int64) if cdf is None else np.searchsorted(cdf, rng.uniform(size=n), side="right").clip(0, n_ev - 1)
            self._cdf[key] = cdf
        cdf = self._cdf[key]
        return rng.integers(0, n_ev, size=n, dtype=np.int64) if cdf is None else np.searchsorted(cdf, rng.uniform(size=n), side="right").clip(0, n_ev - 1)


def with_mc_bootstrap(smp, rng):
    """Shallow copy of sampler ``smp`` whose events come from a fresh Poisson bootstrap of the pool."""
    out = copy.copy(smp)
    out.source = _BootSource(smp.source)
    out.source.new_realisation(rng)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, default=Path("outputs/mu15_lr3"))
    ap.add_argument("--clf-seed", type=int, default=1)
    ap.add_argument("--n-cal", type=int, default=300)
    ap.add_argument("--n-val", type=int, default=200)
    ap.add_argument("--n-draws", type=int, default=256)
    ap.add_argument("--group", type=int, default=10)
    ap.add_argument("--nuis-config", type=Path, default=None, help="config.json whose nuisance section defines the toy/baseline nuisances")
    ap.add_argument("--seed", type=int, default=321)
    ap.add_argument("--modes", default="nominal,prior", help="comma list from nominal, prior, ttbar+30%%, DY+30%% (fixed rate shifts, belt calibrated at that setting)")
    ap.add_argument("--kl-true", default=None, help="comma list of true kl values for the belts (default -3..3); non-default writes kl_matched<tag>_klwide[_s<seed>].json")
    ap.add_argument("--n-fine-bins", type=int, default=60, help="fine bins in ln(1+s/b) before merging")
    ap.add_argument("--max-mc-err", type=float, default=0.10, help="max relative MC error of the total background per bin (30%% is the analysis requirement; 10%% is the optimum of run_kl_bin_scan.py)")
    ap.add_argument("--min-sb", type=float, default=0.5, help="min expected s+b events per bin")
    ap.add_argument("--no-bb", action="store_true", help="plain Poisson profiled fit (no Barlow-Beeston term)")
    ap.add_argument("--no-mc-bootstrap", action="store_true", help="toys from the held-out pools as they are (no per-group Poisson bootstrap)")
    ap.add_argument("--tag", default="", help="suffix for the output json")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    kl_true = KL_TRUE if a.kl_true is None else [float(v) for v in a.kl_true.split(",")]
    t0 = time.time()
    device = resolve_device(a.device)
    cfg = PairsConfig.load_json(a.output_dir / "checkpoints" / "config.json")
    cfg.output_dir = a.output_dir
    if a.nuis_config is not None:   # toys/baseline nuisances from another run (e.g. when the PAIRS model was trained with nuisances off)
        cfg.nuisance = PairsConfig.load_json(a.nuis_config).nuisance
    out = a.output_dir / "kl_matched"
    out.mkdir(exist_ok=True)
    prior = UniformPrior2D(cfg.prior)
    splits, fstats = build_splits(load_or_build_process_cache(cfg.data), cfg.data)
    clf, clf_info = get_classifier("long", a.clf_seed, SimpleNamespace(long_epochs=60, long_batches=200, long_batch_size=2048,
                                   long_patience=8, long_val_size=32768), splits, cfg, device, a.output_dir / "kl_baseline_seeds")
    model, _ = load_checkpoint(a.output_dir / "checkpoints" / "stage3_best.pt", cfg, prior, device)
    model.eval()
    nuis = build_nuisance_model(cfg.nuisance)
    sig = cfg.nuisance.log_sigmas
    tmpl_stat = ProcessSampler(splits["train_s3"], StatOnlyNuisanceModel(), hh_k_factor=cfg.data.hh_k_factor, feature_stats=fstats)
    tmpl_marg = ProcessSampler(splits["train_s3"], nuis, hh_k_factor=cfg.data.hh_k_factor, feature_stats=fstats)
    kw = dict(n_bins=a.n_fine_bins, min_sb_per_bin=a.min_sb, max_bkg_mc_rel_err=a.max_mc_err, seed=a.seed)
    b_nom = BinnedClassifierNuisanceModel(clf, tmpl_stat, fstats, StatOnlyNuisanceModel(), device, n_nuis_samples=1, **kw)
    b_marg = BinnedClassifierNuisanceModel(clf, tmpl_marg, fstats, nuis, device, n_nuis_samples=a.n_draws, **kw)
    edges = b_nom.bin_edges

    # per-process nominal templates (train_s3 pool) for the profiled fit; must add up to the classifier-fit template
    bkgs = list(cfg.data.backgrounds)
    t_bkg = np.stack([np.histogram(b_nom.transform_scores(clf.score_pool(splits["train_s3"].processes[b], device).astype(np.float64)),
                                   bins=edges, weights=splits["train_s3"].processes[b].weights[:, 0])[0] for b in bkgs])
    assert np.allclose(t_bkg.sum(0), b_nom.bkg_templates[0], rtol=1e-6), "process templates do not add up"
    w2_bkg = np.stack([np.histogram(b_nom.transform_scores(clf.score_pool(splits["train_s3"].processes[b], device).astype(np.float64)),
                                    bins=edges, weights=splits["train_s3"].processes[b].weights[:, 0] ** 2)[0] for b in bkgs])
    assert np.allclose(w2_bkg.sum(0), b_nom.bkg_w2_templates[0], rtol=1e-6)
    _, kl_grid, _ = make_theta_grid(prior, n_mu=3, n_kl=61)
    c = np.stack(hh_reweight_coefficients(kl_grid), axis=-1)          # (K, 3)
    h_kl = c @ b_nom.hh_templates[0]                                   # (K, B)
    w2_hh_kl = np.einsum("ka,kc,acb->kb", c, c, b_nom.hh_w2_templates[0])   # (K, B) sum of squared weights at each kl
    tau = None if a.no_bb else bb_tau(t_bkg, w2_bkg, h_kl, w2_hh_kl)
    show = [1.0, 3.0, -1.0]
    emit_template_figure(out / f"profile_templates_s{a.clf_seed}{a.tag}.png", edges, bkgs, t_bkg, w2_bkg, show, np.stack([h_kl[int(np.argmin(np.abs(kl_grid - k)))] for k in show]),
                         np.stack([w2_hh_kl[int(np.argmin(np.abs(kl_grid - k)))] for k in show]), max_rel_err=a.max_mc_err,
                         title=f"profiled-fit templates: classifier long_s{a.clf_seed}, {b_nom.n_bins} bins, max bkg MC err {a.max_mc_err:.0%}, {'plain Poisson' if a.no_bb else 'Barlow-Beeston'}")
    sigma_vec = np.array([sig[b] for b in bkgs] + [sig["HH"]])
    dk = float(kl_grid[1] - kl_grid[0])
    mu1 = np.array([1.0])
    ix = lambda k: int(np.argmin(np.abs(kl_grid - k)))  # noqa: E731

    pools = {}
    for name in ("test", "val"):
        emb = _embed_split(model, splits[name], device=device, batch_size=2048)
        fy = {q: b_nom.transform_scores(clf.score_pool(pool, device).astype(np.float64)) for q, pool in splits[name].processes.items()}
        pools[name] = (ProcessSampler(splits[name], nuis, hh_k_factor=cfg.data.hh_k_factor), emb, fy)
    grid_modes = {"nominal": {}, "ttbar+30%": {"top": 1.3}, "DY+30%": {"DYbb": 1.3}}
    modes = a.modes.split(",")
    assert all(m in grid_modes or m == "prior" for m in modes), modes
    print(f"[matched] setup {time.time()-t0:.0f}s; classifier long_s{a.clf_seed} ({b_nom.n_bins} bins); {len(modes)} modes", flush=True)

    def toys(pool, kl, n, mode, rng):
        base, emb, fy = pools[pool]
        stats = {m: [] for m in METHODS}
        for g in range(0, n, a.group):
            mm = min(a.group, n - g)
            psi = grid_modes[mode] if mode != "prior" else {p: float(np.exp(s * rng.normal())) for p, s in sig.items() if s > 0}
            smp = zm.with_psi(base, psi)
            if not a.no_mc_bootstrap:
                smp = with_mc_bootstrap(smp, rng)
            ds = sample_full_test_sets(smp, prior, fstats, 0, rng, fixed_theta=np.tile([1.0, kl], (mm, 1)))
            tb = (per_set_sums(ds, emb) / np.maximum(ds.n_events.astype(np.float64), 1.0)[:, None]).astype(np.float32)
            lp_pairs = _pairs_logpost_grid(model, tb, ds.n_events, mu1, kl_grid, device, batch_size=64)[:, 0, :]
            cnt = counts_for(ds, fy, edges)
            lp_marg = b_marg.log_likelihood_grid(cnt, mu1, kl_grid, include_mc_stat=True)[:, 0, :]
            ll = profile_loglik(cnt, t_bkg, h_kl, sigma_vec, tau=tau)
            stats["pairs"].append(hpd_level(lp_pairs))
            stats["marg"].append(hpd_level(lp_marg))
            stats["prof"].append(2.0 * (ll.max(axis=1, keepdims=True) - ll))
        return {m: np.concatenate(v) for m, v in stats.items()}

    rng = np.random.default_rng(a.seed)
    thr = {m: {k: {lv: np.zeros(len(kl_true)) for lv in LEVELS} for k in METHODS} for m in modes}
    val = {}
    for mode in modes:
        for i, kl in enumerate(kl_true):
            tt = toys("test", kl, a.n_cal, mode, rng)
            for k in METHODS:
                qs = np.quantile(tt[k][:, ix(kl)], LEVELS)
                for lv, q in zip(LEVELS, qs):
                    thr[mode][k][lv][i] = q
            val[(mode, kl)] = toys("val", kl, a.n_val, mode, rng)
        print(f"[matched] mode {mode} done {time.time()-t0:.0f}s", flush=True)

    res = {}
    for mode in modes:
        for k in METHODS:
            cov_l, len_l, len_kl = [], [], []
            for lv in LEVELS:
                ac = np.interp(kl_grid, kl_true, thr[mode][k][lv])
                cov, wid = [], []
                for kl in kl_true:
                    ins = val[(mode, kl)][k] <= ac[None, :]
                    cov.append(float(np.mean(ins[:, ix(kl)])))
                    wid.append(float(np.median(ins.sum(1) * dk)))
                len_kl.append(wid)
                cov_l.append(float(np.mean(cov)))
                len_l.append(float(np.mean(wid)))
            cov_m = np.maximum.accumulate(np.array(cov_l))      # enforce monotone coverage for the inversion
            matched = {}
            for t in TARGETS:
                lvl = float(np.interp(t, cov_m, np.array(LEVELS)))
                matched[str(t)] = {"level": lvl, "length": float(np.interp(lvl, LEVELS, len_l)),
                                   "length_by_kl": [float(np.interp(lvl, LEVELS, np.array(len_kl)[:, j])) for j in range(len(kl_true))]}
            res[f"{mode}/{k}"] = {"levels": list(LEVELS), "mean_cov": cov_l, "mean_len": len_l, "matched": matched}
            print(f"[matched] {mode}/{k}: " + ", ".join(f"cov {t}: level {v['level']:.2f} len {v['length']:.2f}" for t, v in matched.items()), flush=True)
    tag = ("" if a.modes == "nominal,prior" else "_shifts") + ("" if a.kl_true is None else "_klwide") + a.tag
    (out / (f"kl_matched{tag}.json" if a.clf_seed == 1 else f"kl_matched{tag}_s{a.clf_seed}.json")).write_text(json.dumps(
        {"kl_true": kl_true, "classifier": clf_info, "args": vars(a) | {"output_dir": str(a.output_dir)}, "results": res}, indent=2, default=str))
    print(f"[matched] done {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
