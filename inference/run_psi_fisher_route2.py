"""Route 2: how well do the data constrain the rate nuisances psi, from the (mu, kl) posteriors alone?

Background (see findings/PAIRSvsClassifier.md and the NPLR notes): PAIRS outputs a posterior over theta = (mu, kl) only. Its
width and its response to psi, measured by forward simulation, constrain the psi-information in the *visible* direction
without a psi-posterior. In the Gaussian approximation, with joint Fisher information [[I_tt, A], [A^T, I_pp]] and
prior precision P on psi (log-rates, P = diag(1/sigma_k^2)):

  psi known (model trained with nuisances off, toys at nominal psi) : cov  C_fix  = I_tt^-1
  psi marginalised (model trained over the prior, toys prior-pred.)  : cov  C_marg = (I_tt - A (I_pp + P)^-1 A^T)^-1
  impact of a 1-sigma_k shift of psi_k on the posterior mean (fixed-psi model): R_k = C_fix A_k sigma_k

If the data carried no information about psi beyond what is tied to theta (the minimum, I_pp = A^T C_fix A), then
C_marg - C_fix = Sigma_imp := sum_k R_k R_k^T.  If the data constrain psi strongly, C_marg -> C_fix.  So the ratio
rho = (C_marg - C_fix) / Sigma_imp (per theta component, and generalised eigenvalues) lies in [0, 1]: 1 = psi constrained
only through its correlation with theta (the prior does the work), 0 = psi perfectly known. For one effective nuisance
the implied posterior sd of psi in prior-sigma units is sqrt((1 - C_fix/C_marg) / kappa), kappa = s^2 / C_fix (s = impact),
to be compared with the prior (1.0) and with the minimum-information value 1/sqrt(1 + kappa).

Procedure. For a few true points theta0 = (mu, kl) and each of two PAIRS runs (a = abl_nonuis: trained at nominal psi;
b = mu15_lr3: trained over the psi prior), draw VAL-pool toy sets at (a) nominal psi, (b) each psi_k shifted by +-0.5 prior
sigma (impacts rescaled to 1 sigma, linear), (c) psi drawn from the prior. For each toy compute the posterior over the (mu, kl) grid and its mean and covariance.
Stored per (model, theta0, setting): mean of posterior means, mean posterior covariance, covariance of posterior means.
The analysis then forms impacts, C_fix, C_marg, rho and a linearity check (fixed-psi model on prior-predictive toys:
E[(m-theta0)(m-theta0)^T] should be ~ V_nominal + Sigma_imp).

Caveats: Gaussian/Fisher picture is local; the kl posterior can be two-humped and the mu prior is truncated at 0, hence
theta0 away from the boundaries and the comparison of mean posterior covariance to the empirical scatter of posterior
means (both stored). The two models have different embedders, so C_marg - C_fix also contains a network difference.

Memory: one model at a time, VAL pool embedding only (same footprint as run_kl_matched.py minus the baseline classifier).
Example: cd inference && uv run python run_psi_fisher_route2.py --device mps > outputs/psi_fisher_route2.log
Outputs: outputs/psi_fisher_route2/psi_fisher_route2.json (+ stdout table). Finding: findings/PAIRSvsClassifier.md (section 4.6).
"""
from __future__ import annotations

import argparse, gc, json, time
from pathlib import Path

import numpy as np
import torch

import run_z0_map as zm
from pairs_bbtautau.benchmarks import sample_full_test_sets
from pairs_bbtautau.config import PairsConfig, resolve_device
from pairs_bbtautau.data import build_splits, load_or_build_process_cache
from pairs_bbtautau.physics import ProcessSampler, UniformPrior2D, build_nuisance_model
from pairs_bbtautau.stages import _embed_split, load_checkpoint
from run_binned_classifier import _pairs_logpost_grid
from run_z0_comparison import per_set_sums

MODELS = {"fixed": "outputs/abl_nonuis", "marg": "outputs/mu15_lr3"}
THETA0 = [(1.0, 1.0), (3.0, 1.0), (3.0, -1.0)]


def posterior_moments(lp: np.ndarray, mu_grid: np.ndarray, kl_grid: np.ndarray):
    """Mean (n, 2), covariance (n, 2, 2) and edge mass (n,) of the normalised grid posterior; lp is (n, n_mu, n_kl)."""
    n = lp.shape[0]
    w = np.exp(lp - lp.max(axis=(1, 2), keepdims=True))
    w /= w.sum(axis=(1, 2), keepdims=True)
    mm, kk = np.meshgrid(mu_grid, kl_grid, indexing="ij")
    mean = np.stack([(w * mm).sum((1, 2)), (w * kk).sum((1, 2))], axis=-1)
    dm, dk = mm[None] - mean[:, 0, None, None], kk[None] - mean[:, 1, None, None]
    cov = np.empty((n, 2, 2))
    cov[:, 0, 0] = (w * dm * dm).sum((1, 2))
    cov[:, 1, 1] = (w * dk * dk).sum((1, 2))
    cov[:, 0, 1] = cov[:, 1, 0] = (w * dm * dk).sum((1, 2))
    edge = w[:, -1, :].sum(1) + w[:, :, 0].sum(1) + w[:, :, -1].sum(1)   # upper mu edge and both kl edges (mu = 0 is the prior edge)
    return mean, cov, edge


def run_model(name, outdir, a, splits, fstats, data_cfg, nuis, sig, device):
    cfg = PairsConfig.load_json(Path(outdir) / "checkpoints" / "config.json")
    prior = UniformPrior2D(cfg.prior)
    model, _ = load_checkpoint(Path(outdir) / "checkpoints" / "stage3_best.pt", cfg, prior, device)
    model.eval()
    emb = _embed_split(model, splits["val"], device=device, batch_size=2048)
    base = ProcessSampler(splits["val"], nuis, hh_k_factor=data_cfg.hh_k_factor)
    mu_grid = np.arange(0.0, a.mu_max + 1e-9, a.dmu)
    kl_grid = np.arange(cfg.prior.kl_min, cfg.prior.kl_max + 1e-9, a.dkl)
    params = [p for p, s in sig.items() if s > 0]
    settings = [("nominal", {})]
    for p in params:
        settings += [(f"{p}+", {p: float(np.exp(a.shift_frac * sig[p]))}), (f"{p}-", {p: float(np.exp(-a.shift_frac * sig[p]))})]
    settings.append(("prior", None))
    res = {}
    for it, (mu0, kl0) in enumerate(THETA0):
        for isx, (sname, psi_fixed) in enumerate(settings):
            rng = np.random.default_rng(np.random.SeedSequence([a.seed, it, isx]))   # same toy stream for both models
            means, covs, edges = [], [], []
            for g in range(0, a.n_toys, a.group):
                mm_ = min(a.group, a.n_toys - g)
                psi = psi_fixed if psi_fixed is not None else {p: float(np.exp(sig[p] * rng.normal())) for p in params}
                ds = sample_full_test_sets(zm.with_psi(base, psi), prior, fstats, 0, rng, fixed_theta=np.tile([mu0, kl0], (mm_, 1)))
                tb = (per_set_sums(ds, emb) / np.maximum(ds.n_events.astype(np.float64), 1.0)[:, None]).astype(np.float32)
                lp = _pairs_logpost_grid(model, tb, ds.n_events, mu_grid, kl_grid, device, batch_size=32)
                m, c, e = posterior_moments(lp, mu_grid, kl_grid)
                means.append(m); covs.append(c); edges.append(e)
            m, c, e = np.concatenate(means), np.concatenate(covs), np.concatenate(edges)
            res[f"{mu0},{kl0}/{sname}"] = {
                "n": len(m), "mean_of_means": m.mean(0).tolist(), "mean_cov": c.mean(0).tolist(),
                "cov_of_means": np.cov(m.T).tolist(), "mse_about_truth": (((m - [mu0, kl0])[:, :, None] * (m - [mu0, kl0])[:, None, :]).mean(0)).tolist(),
                "se_mean": (m.std(0, ddof=1) / np.sqrt(len(m))).tolist(), "edge_mass_mean": float(e.mean())}
        print(f"[psi-fisher] {name} theta0=({mu0},{kl0}) done {time.time()-t0:.0f}s", flush=True)
    del model, emb
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    return res, params


def analyse(res_f, res_m, params, sig, shift_frac):
    out = {}
    for key in sorted({k.split("/")[0] for k in res_f}):
        g = lambda r, s, f: np.array(r[f"{key}/{s}"][f])  # noqa: E731
        c_fix = g(res_f, "nominal", "mean_cov")
        c_marg = g(res_m, "prior", "mean_cov")
        imp = {p: (g(res_f, f"{p}+", "mean_of_means") - g(res_f, f"{p}-", "mean_of_means")) / (2.0 * shift_frac) for p in params}
        imp_se = {p: float(np.sqrt((g(res_f, f"{p}+", "se_mean") ** 2 + g(res_f, f"{p}-", "se_mean") ** 2).mean()) / 2.0) for p in params}
        sigma_imp = sum(np.outer(v, v) for v in imp.values())
        imp_marg = {p: (g(res_m, f"{p}+", "mean_of_means") - g(res_m, f"{p}-", "mean_of_means")) / (2.0 * shift_frac) for p in params}
        d = c_marg - c_fix
        rho_diag = np.diag(d) / np.diag(sigma_imp)
        try:
            rho_eig = np.sort(np.linalg.eigvals(np.linalg.solve(sigma_imp, d)).real)
        except np.linalg.LinAlgError:
            rho_eig = np.full(2, np.nan)
        kappa = np.diag(sigma_imp) / np.diag(c_fix)
        frac = np.clip(1.0 - np.diag(c_fix) / np.diag(c_marg), 0, None)
        sd_psi = np.sqrt(frac / kappa)
        out[key] = {
            "C_fix": c_fix.tolist(), "C_marg": c_marg.tolist(),
            "sd_fix": np.sqrt(np.diag(c_fix)).tolist(), "sd_marg": np.sqrt(np.diag(c_marg)).tolist(),
            "impact_fixed_model_per_1sigma": {p: v.tolist() for p, v in imp.items()},
            "impact_se": imp_se,
            "impact_marg_model_per_1sigma": {p: v.tolist() for p, v in imp_marg.items()},
            "Sigma_imp_sd": np.sqrt(np.diag(sigma_imp)).tolist(),
            "rho_by_component": rho_diag.tolist(), "rho_generalised_eig": rho_eig.tolist(),
            "kappa": kappa.tolist(), "implied_psi_sd_prior_units": sd_psi.tolist(), "min_info_psi_sd": (1 / np.sqrt(1 + kappa)).tolist(),
            "linearity_check": {
                "fixed_model_prior_toys_mse_diag": np.diag(g(res_f, "prior", "mse_about_truth")).tolist(),
                "predicted_diag(V_nominal_mse + Sigma_imp)": (np.diag(g(res_f, "nominal", "mse_about_truth")) + np.diag(sigma_imp)).tolist(),
                "marg_model_prior_toys_mse_diag": np.diag(g(res_m, "prior", "mse_about_truth")).tolist(),
                "marg_model_prior_toys_mean_posterior_var_diag": np.diag(c_marg).tolist()},
            "edge_mass": {"fixed": res_f[f"{key}/nominal"]["edge_mass_mean"], "marg": res_m[f"{key}/prior"]["edge_mass_mean"]},
        }
    return out


def main() -> None:
    global t0
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-toys", type=int, default=150)
    ap.add_argument("--group", type=int, default=10)
    ap.add_argument("--mu-max", type=float, default=8.0)
    ap.add_argument("--dmu", type=float, default=0.25)
    ap.add_argument("--dkl", type=float, default=0.25)
    ap.add_argument("--shift-frac", type=float, default=0.5, help="psi_k shifted by +-shift_frac prior sigmas (log-rate) for the impacts; impacts are divided by it (per 1 sigma, linear)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", type=Path, default=Path("outputs/psi_fisher_route2"))
    a = ap.parse_args()
    t0 = time.time()
    device = resolve_device(a.device)
    cfg_m = PairsConfig.load_json(Path(MODELS["marg"]) / "checkpoints" / "config.json")
    cfg_f = PairsConfig.load_json(Path(MODELS["fixed"]) / "checkpoints" / "config.json")
    assert cfg_m.data == cfg_f.data, "the two runs must share the data/split config"
    splits, fstats = build_splits(load_or_build_process_cache(cfg_m.data), cfg_m.data)
    nuis, sig = build_nuisance_model(cfg_m.nuisance), cfg_m.nuisance.log_sigmas   # toy nuisances = the prior of the marginalised run
    a.out.mkdir(parents=True, exist_ok=True)
    print(f"[psi-fisher] setup {time.time()-t0:.0f}s, device {device}", flush=True)
    res_f, params = run_model("fixed", MODELS["fixed"], a, splits, fstats, cfg_m.data, nuis, sig, device)
    res_m, _ = run_model("marg", MODELS["marg"], a, splits, fstats, cfg_m.data, nuis, sig, device)
    ana = analyse(res_f, res_m, params, sig, a.shift_frac)
    (a.out / "psi_fisher_route2.json").write_text(json.dumps(
        {"args": {k: str(v) for k, v in vars(a).items()}, "sigmas": sig, "fixed": res_f, "marg": res_m, "analysis": ana}, indent=2))
    for key, r in ana.items():
        print(f"\n=== theta0 (mu, kl) = {key} ===")
        print(f"sd(mu, kl)  fixed-psi model {np.round(r['sd_fix'], 3)}  marginalised model {np.round(r['sd_marg'], 3)}")
        print("impact of +1 prior-sigma on posterior mean (fixed-psi model), (d mu, d kl):")
        for p in params:
            print(f"  {p:6s} {np.round(r['impact_fixed_model_per_1sigma'][p], 3)}  (se {r['impact_se'][p]:.3f})   marg model {np.round(r['impact_marg_model_per_1sigma'][p], 3)}")
        print(f"rho by component {np.round(r['rho_by_component'], 2)}  generalised eig {np.round(r['rho_generalised_eig'], 2)}")
        print(f"implied psi sd (prior units) {np.round(r['implied_psi_sd_prior_units'], 2)} vs min-info {np.round(r['min_info_psi_sd'], 2)}")
        print(f"linearity: {json.dumps(r['linearity_check'])}")
    print(f"[psi-fisher] done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
