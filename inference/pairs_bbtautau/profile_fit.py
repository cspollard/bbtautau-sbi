"""Nuisance-profiled binned Poisson fit with log-normal rate constraints (batched damped Newton).

Model for one binned dataset ``n`` (B bins) at fixed (mu, kl):

    lambda_b = sum_p exp(theta_p) T_pb + mu exp(theta_s) H_b(kl),   theta ~ N(0, sigma^2) per nuisance,

with T_pb the nominal background-process templates and H_b(kl) the HH template at ``kl``. ``profile_loglik`` returns
max_theta [ sum_b (n_b ln lambda_b - lambda_b) - sum_p theta_p^2 / (2 sigma_p^2) ] (constants in n dropped, so
differences between hypotheses are meaningful).

Template MC statistics (Barlow-Beeston "lite"): pass ``tau`` (K, B), the effective MC counts of the nominal total template
per bin, tau = lambda_nom^2 / sum_w2 (see ``bb_tau``). Each bin gets a scale factor gamma_b with Poisson(tau_b | gamma_b tau_b)
constraint, profiled analytically (gamma_b = (n_b + tau_b) / (lambda_b + tau_b)); the bin log-likelihood becomes
n ln(gamma lambda) - gamma lambda + tau ln(gamma tau) - gamma tau - ln Gamma(tau + 1). ``tau=None`` is plain Poisson
(and the ``tau -> inf`` limit of the same expression).
"""
from __future__ import annotations

import numpy as np
from scipy.special import gammaln


def bb_tau(t_bkg, w2_bkg, h_kl, w2_hh_kl, mu: float = 1.0, eps: float = 1e-12):
    """Effective MC counts tau (K, B) of the nominal total template: (sum_p T_pb + mu H_b)^2 / (sum_p W_pb + mu^2 W^H_b).

    t_bkg / w2_bkg: (P, B) background templates and sums of squared weights; h_kl / w2_hh_kl: (K, B) HH template and sum
    of squared weights at each kl (signal rate nuisance at nominal)."""
    lam = t_bkg.sum(0)[None] + mu * h_kl
    var = w2_bkg.sum(0)[None] + mu**2 * w2_hh_kl
    return lam**2 / np.maximum(var, eps)


def profile_loglik(
    counts: np.ndarray,      # (G, B) observed bin counts
    t_bkg: np.ndarray,       # (P, B) nominal background templates, one row per constrained background
    h_kl: np.ndarray,        # (K, B) HH template at mu = 1 for each kl (before the HH rate nuisance)
    sigma: np.ndarray,       # (P + 1,) log-normal widths: P backgrounds then the HH rate
    mu: float = 1.0,
    tau: np.ndarray | None = None,   # (K, B) effective MC counts (Barlow-Beeston-lite); None = plain Poisson
    iters: int = 40,
    eps: float = 1e-9,
    return_theta: bool = False,
):
    """Profiled log-likelihood, shape (G, K) (and the fitted theta, (G, K, P+1), if ``return_theta``)."""
    n = np.asarray(counts, dtype=np.float64)[:, None, :]            # (G, 1, B)
    g_, _, b_ = n.shape
    k_ = h_kl.shape[0]
    p_ = t_bkg.shape[0]
    inv_s2 = 1.0 / np.asarray(sigma, dtype=np.float64) ** 2          # (P+1,)
    # unit templates per nuisance, (K, P+1, B): rows 0..P-1 backgrounds (same for every kl), row P the HH template
    unit = np.concatenate([np.broadcast_to(t_bkg[None], (k_, p_, b_)), (mu * h_kl)[:, None, :]], axis=1)
    theta = np.zeros((g_, k_, p_ + 1))
    tau_ = None if tau is None else np.asarray(tau, dtype=np.float64)[None]   # (1, K, B)
    if tau_ is not None:
        tau_ = np.maximum(tau_, 1e-6)

    def parts(th):
        m = np.exp(th)[..., None] * unit[None]                       # (G, K, P+1, B)
        lam = np.maximum(m.sum(axis=2), eps)                         # (G, K, B)
        if tau_ is None:
            llb = n * np.log(lam) - lam
        else:
            gam = (n + tau_) / (lam + tau_)
            llb = n * np.log(gam * lam) - gam * lam + tau_ * np.log(gam * tau_) - gam * tau_ - gammaln(tau_ + 1.0)
        ll = llb.sum(-1) - 0.5 * (th**2 * inv_s2).sum(-1)
        return m, lam, ll

    m, lam, ll = parts(theta)
    rho = np.full((g_, k_), 1e-3)
    for _ in range(iters):
        if tau_ is None:
            r = n / lam - 1.0                                        # d ll_b / d lambda_b, (G, K, B)
            w2 = n / lam**2                                          # -d2 ll_b / d lambda_b^2
        else:                                                        # profiled-gamma bin likelihood: n ln lam - (n+tau) ln(lam+tau)
            r = n / lam - (n + tau_) / (lam + tau_)
            w2 = n / lam**2 - (n + tau_) / (lam + tau_) ** 2
        grad = np.einsum("gkpb,gkb->gkp", m, r) - theta * inv_s2
        hess = -np.einsum("gkpb,gkqb,gkb->gkpq", m, m, w2)
        diag = np.einsum("gkpb,gkb->gkp", m, r) - inv_s2
        hess = hess + np.einsum("gkp,pq->gkpq", diag, np.eye(p_ + 1))
        neg = -hess + rho[..., None, None] * np.eye(p_ + 1)
        step = np.linalg.solve(neg, grad[..., None])[..., 0]
        step = np.clip(step, -2.0, 2.0)
        scale = np.ones((g_, k_))
        done = np.zeros((g_, k_), dtype=bool)
        for _ls in range(12):
            th_new = theta + scale[..., None] * step
            m_n, lam_n, ll_n = parts(th_new)
            ok = ll_n >= ll - 1e-12
            upd = ok & ~done
            theta = np.where(upd[..., None], th_new, theta)
            m = np.where(upd[..., None, None], m_n, m)
            lam = np.where(upd[..., None], lam_n, lam)
            ll = np.where(upd, ll_n, ll)
            done |= ok
            if done.all():
                break
            scale = np.where(done, scale, scale * 0.5)
        rho = np.where(done, np.maximum(rho * 0.3, 1e-8), np.minimum(rho * 10.0, 1e6))
        if np.max(np.abs(grad)) < 1e-7:
            break
    return (ll, theta) if return_theta else ll


def emit_template_figure(path, edges, proc_names, t_bkg, w2_bkg, kl_vals, h_kl, w2_hh_kl, max_rel_err=None, title=""):
    """Always-emitted diagnostic of the profiled-fit templates: PNG at ``path`` (+ a .json table next to it).

    Top: stacked background templates (per process) and the HH signal at the given kl values, against the binned
    observable ln(1 + s/b) of the classifier score (bin index; ticks are the bin edges), with the total-background MC-stat
    band. Bottom: s/b per bin for each kl, and the relative MC error of the total background (the binning cap as a line).
    ``kl_vals`` (V,), ``h_kl`` / ``w2_hh_kl`` (V, B) are the HH template and sum of squared weights at those kl values.
    """
    import json
    from pathlib import Path
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(path)
    nb = t_bkg.shape[1]
    x = np.arange(nb)
    tot = t_bkg.sum(0)
    err_b = np.sqrt(w2_bkg.sum(0))
    rel_b = err_b / np.maximum(tot, 1e-12)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1.6]}, constrained_layout=True)
    bottom = np.zeros(nb)
    cols = plt.get_cmap("Set2")(np.linspace(0, 1, max(len(proc_names), 3)))
    for i, nm in enumerate(proc_names):
        a1.bar(x, t_bkg[i], bottom=bottom, width=0.96, color=cols[i], edgecolor="k", linewidth=0.3, label=nm)
        bottom += t_bkg[i]
    a1.bar(x, 2 * err_b, bottom=tot - err_b, width=0.96, fill=False, hatch="////", edgecolor="gray", linewidth=0, label="bkg MC stat")
    sig_cols = ["#D55E00", "#0072B2", "#009E73", "#CC79A7"]
    for j, kl in enumerate(kl_vals):
        a1.step(np.r_[x - 0.48, x[-1] + 0.48], np.r_[h_kl[j], h_kl[j][-1]], where="post", color=sig_cols[j % 4], lw=2, label=rf"HH $\kappa_\lambda$={kl:g}")
        a1.errorbar(x, h_kl[j], yerr=np.sqrt(w2_hh_kl[j]), fmt="none", ecolor=sig_cols[j % 4], elinewidth=1, capsize=2)
    a1.set_yscale("log")
    a1.set_ylim(max(min(h_kl.min(), 1e-2), 1e-3) * 0.3, tot.max() * 2e3)
    a1.set_ylabel("expected events"); a1.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
    if title:
        a1.set_title(title, fontsize=10)
    for j, kl in enumerate(kl_vals):
        a2.plot(x, h_kl[j] / np.maximum(tot, 1e-12), "o-", color=sig_cols[j % 4], label=rf"s/b, $\kappa_\lambda$={kl:g}")
    a2.set_yscale("log"); a2.set_ylabel("s / b")
    a3 = a2.twinx()
    a3.bar(x, rel_b, width=0.5, color="gray", alpha=0.35)
    if max_rel_err is not None:
        a3.axhline(max_rel_err, color="gray", ls="--", lw=1)
    a3.set_ylabel("bkg MC rel. err. (bars)"); a3.set_ylim(0, max(0.4, float(rel_b.max()) * 1.1))
    e = np.asarray(edges, dtype=float)
    lab = ["0" if not np.isfinite(v) and v < 0 else ("inf" if not np.isfinite(v) else f"{v:.2f}") for v in e]
    a2.set_xticks(np.arange(-0.5, nb + 0.5)); a2.set_xticklabels(lab, fontsize=7, rotation=90)
    a2.set_xlabel(r"classifier observable $\ln(1+s/b)$ (bin edges)"); a2.legend(frameon=False, fontsize=8, loc="upper left")
    fig.savefig(path, dpi=150); plt.close(fig)
    path.with_suffix(".json").write_text(json.dumps({
        "edges": [float(v) for v in e], "processes": list(proc_names), "t_bkg": np.asarray(t_bkg).tolist(), "w2_bkg": np.asarray(w2_bkg).tolist(),
        "kl": [float(v) for v in kl_vals], "h_kl": np.asarray(h_kl).tolist(), "w2_hh_kl": np.asarray(w2_hh_kl).tolist(),
        "bkg_total_rel_mc_err": rel_b.tolist()}, indent=1))
