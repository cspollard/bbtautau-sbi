import numpy as np
from scipy.optimize import minimize

from scipy.special import gammaln

from pairs_bbtautau.profile_fit import bb_tau, profile_loglik


def test_matches_scipy():
    rng = np.random.default_rng(0)
    b, p, k = 6, 3, 4
    t = rng.uniform(50, 500, size=(p, b))
    h = rng.uniform(0.0, 3.0, size=(k, b))
    sig = np.array([0.5, 0.5, 0.2, 0.06])
    n = rng.poisson(t.sum(0) * 1.1 + h[0] * 2.0)[None].astype(float)
    ll = profile_loglik(n, t, h, sig)
    for j in range(k):
        def nll(th):
            lam = (np.exp(th[:p])[:, None] * t).sum(0) + np.exp(th[p]) * h[j]
            return -((n[0] * np.log(lam) - lam).sum() - 0.5 * (th**2 / sig**2).sum())
        r = minimize(nll, np.zeros(p + 1), method="BFGS", options={"gtol": 1e-9})
        assert abs(-r.fun - ll[0, j]) < 1e-5, (j, -r.fun, ll[0, j])


def test_bb_matches_scipy_and_poisson_limit():
    rng = np.random.default_rng(1)
    b, p, k = 5, 2, 3
    t = rng.uniform(20, 200, size=(p, b))
    h = rng.uniform(0.5, 4.0, size=(k, b))
    w2t = (t / rng.uniform(5, 30, size=(p, b))) * (t / 20.0)   # sum w^2 for ~5-30 effective events
    w2h = h * h / rng.uniform(3, 10, size=(k, b))
    sig = np.array([0.5, 0.5, 0.06])
    n = rng.poisson(t.sum(0) + h[0])[None].astype(float)
    tau = bb_tau(t, w2t, h, w2h)
    ll = profile_loglik(n, t, h, sig, tau=tau)
    for j in range(k):
        def nll(th):
            lam = (np.exp(th[:p])[:, None] * t).sum(0) + np.exp(th[p]) * h[j]
            g = (n[0] + tau[j]) / (lam + tau[j])
            llb = n[0] * np.log(g * lam) - g * lam + tau[j] * np.log(g * tau[j]) - g * tau[j] - gammaln(tau[j] + 1)
            return -(llb.sum() - 0.5 * (th**2 / sig**2).sum())
        r = minimize(nll, np.zeros(p + 1), method="BFGS", options={"gtol": 1e-9})
        assert abs(-r.fun - ll[0, j]) < 1e-5, (j, -r.fun, ll[0, j])
    # tau -> infinity recovers plain Poisson up to the (hypothesis-dependent) constant that tau carries
    big = np.full_like(tau, 1e9)
    d_bb = profile_loglik(n, t, h, sig, tau=big)
    d_po = profile_loglik(n, t, h, sig)
    assert np.allclose(d_bb - d_bb[0, 0], d_po - d_po[0, 0], atol=1e-3)
