"""Tests for the reference multiclass density-ratio ensemble (``pairs_bbtautau.reference_ratio``)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.special import log_softmax, logsumexp

from pairs_bbtautau.config import ModelConfig
from pairs_bbtautau.data import SplitDataset, SplitProcessPool
from pairs_bbtautau.physics import hh_reweight_coefficients
from pairs_bbtautau.reference_ratio import (
    Calibration,
    ClassBatcher,
    RatioEstimator,
    ReferenceRatioEnsemble,
    closure_table,
    fit_calibration,
    linear_statistic_z,
    pool_targets,
    train_ratio_member,
    weighted_cross_entropy,
)

BKG = ("top", "DYbb", "ZH")
CLASSES = ("HH_kl1", "HH_kl0", "HH_kl2") + BKG
W_HH = np.array([12.0, 24.0, 5.7])
B_Y = {"top": 4800.0, "DYbb": 1900.0, "ZH": 17.0}


def _estimator() -> RatioEstimator:
    return RatioEstimator(CLASSES, W_HH, dict(B_Y))


@pytest.mark.parametrize("kl", [1.0, 0.0, 2.0, 0.5, 2.4, -3.0, 5.0])
def test_estimator_matches_direct_density_formulae(kl: float) -> None:
    rng = np.random.default_rng(0)
    n = 2000
    lnf = rng.normal(scale=2.0, size=(n, len(CLASSES)))  # true ln f_c(x) at n points
    shift = rng.normal(scale=5.0, size=(n, 1))  # per-event constant: must not matter
    logf = log_softmax(lnf, axis=1) + shift
    est = _estimator()
    psi = {"top": 1.3, "DYbb": 0.8}
    c = np.array(hh_reweight_coefficients(kl))
    s = np.exp(lnf[:, :3]) @ (c * W_HH)
    b = np.exp(lnf[:, 3:]) @ (np.array([psi.get(p, 1.0) for p in BKG]) * np.array([B_Y[p] for p in BKG]))
    got = est.log_s_over_b(logf, kl, psi)
    ok = s > 1e-6 * (np.exp(lnf[:, :3]) @ np.abs(c * W_HH))
    np.testing.assert_allclose(got[ok], np.log(s[ok] / b[ok]), rtol=0, atol=1e-9)
    assert np.all(np.isfinite(got))  # floor where the basis combination is negative
    np.testing.assert_allclose(est.log1p_mu_s_over_b(logf, 2.5, kl, psi)[ok], np.log1p(2.5 * s[ok] / b[ok]), atol=1e-9)
    S, B = est.signal_yield(kl), est.background_yield(psi)
    assert S == pytest.approx(float(c @ W_HH))
    np.testing.assert_allclose(est.log_ps_over_pb(logf, kl, psi) + math.log(S / B), got, atol=1e-9)
    # class-over-background ratios: Y_c f_c / b
    y = np.concatenate([W_HH, [B_Y[p] for p in BKG]])
    np.testing.assert_allclose(est.log_class_over_bkg(logf, psi), lnf + np.log(y) - np.log(b)[:, None], atol=1e-9)


def _pool(rng: np.random.Generator, n: int, evt_mean: np.ndarray, weights: np.ndarray) -> SplitProcessPool:
    return SplitProcessPool(
        name="x",
        jet_features=rng.normal(size=(n, 4, 3)).astype(np.float32),
        jet_mask=np.ones((n, 4), dtype=bool),
        evt_features=(rng.normal(size=(n, 2)) + evt_mean).astype(np.float32),
        raw_jets=np.zeros((n, 4, 6), dtype=np.float32),
        weights=weights,
    )


# Synthetic truth: backgrounds are unit Gaussians in the 2 event features with these means; HH events
# are N(MU_HH, I) with basis weights w_j = exp(A_J[j] * x0), so f_j = N(MU_HH + A_J[j] e0, I) exactly.
MU_B = {"top": np.array([0.0, 0.0]), "DYbb": np.array([1.0, -0.5]), "ZH": np.array([1.5, 1.5])}
MU_HH = np.array([2.0, 1.0])
A_J = np.array([0.0, -0.8, 0.8])


def _synthetic_split(name: str, seed: int, n_bkg: int = 6000, n_hh: int = 6000) -> SplitDataset:
    rng = np.random.default_rng(seed)
    procs = {}
    for p in BKG:
        procs[p] = _pool(rng, n_bkg, MU_B[p], np.full((n_bkg, 1), B_Y[p] / n_bkg))
    hh = _pool(rng, n_hh, MU_HH, np.zeros((n_hh, 3)))
    x0 = hh.evt_features[:, 0].astype(np.float64) - MU_HH[0]
    w = np.exp(A_J[None, :] * x0[:, None])  # E[exp(a x0)] = exp(a^2/2)
    hh.weights = w / w.sum(axis=0) * W_HH / 3.0  # yields W_HH/3 (K-factor 3 restores W_HH)
    procs["HH"] = hh
    return SplitDataset(split_name=name, processes=procs, backgrounds=BKG, signal="HH")


def _true_lnf(evt: np.ndarray) -> np.ndarray:
    def lg(m):
        return -0.5 * ((evt - m) ** 2).sum(axis=1)

    cols = [lg(MU_HH + a * np.array([1.0, 0.0])) for a in A_J] + [lg(MU_B[p]) for p in BKG]
    return np.stack(cols, axis=1)


def test_pool_targets_and_batcher_class_balance() -> None:
    split = _synthetic_split("t", 1)
    tg = pool_targets(split)
    u = np.concatenate([v[0] for v in tg.values()])
    yu = sum((v[0][:, None] * v[1]).sum(axis=0) for v in tg.values())
    assert u.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(yu, np.full(len(CLASSES), 1.0 / len(CLASSES)), rtol=1e-10)
    np.testing.assert_allclose(tg["HH"][1].sum(axis=1), 1.0)
    jf, jm, ef, y = ClassBatcher(split).draw(20000, np.random.default_rng(3))
    assert jf.shape[0] == y.shape[0] == 20000 * len(CLASSES)
    np.testing.assert_allclose(y.mean(axis=0), 1.0 / len(CLASSES), atol=0.004)


def test_fit_calibration_recovers_distortion() -> None:
    rng = np.random.default_rng(5)
    n, c = 60000, 4
    true = log_softmax(rng.normal(scale=2.0, size=(n, c)), axis=1)
    lab = (rng.uniform(size=(n, 1)) > np.cumsum(np.exp(true), axis=1)).sum(axis=1)
    y = np.eye(c)[lab]
    u = np.full(n, 1.0 / n)
    distorted = log_softmax(1.7 * true + np.array([0.0, 0.5, -0.3, 1.0]), axis=1)
    cal = fit_calibration(distorted, y, u, "temp_bias")
    assert 1.0 / cal.A[0, 0] == pytest.approx(1.7, rel=0.03)
    assert np.abs(cal.apply(distorted) - true).mean() < 0.03
    ce = {m: weighted_cross_entropy(fit_calibration(distorted, y, u, m).apply(distorted), y, u) for m in ("none", "temp_bias", "matrix")}
    assert ce["temp_bias"] < ce["none"] - 0.01
    assert ce["matrix"] <= ce["temp_bias"] + 1e-4
    ident = fit_calibration(true, y, u, "temp_bias")
    assert ident.A[0, 0] == pytest.approx(1.0, abs=0.03)


def test_closure_table_detects_miscalibration() -> None:
    rng = np.random.default_rng(2)
    x_den = rng.normal(size=400000)
    x_num = rng.normal(loc=1.0, size=100000)
    w_num = np.full(len(x_num), 0.5)  # num yield 50000, den yield 400000
    r_true = 50000 / 400000 * np.exp(x_den - 0.5)
    edges = np.linspace(-2, 3, 11)
    good = closure_table(x_num, w_num, x_den, np.ones_like(x_den) * r_true, edges)
    pull = (good["R"] - 1) / good["R_err"]
    assert np.all(np.abs(pull) < 4)
    bad = closure_table(x_num, w_num, x_den, r_true * np.exp(0.3 * x_den), edges)
    assert np.max(np.abs((bad["R"] - 1) / bad["R_err"])) > 10
    # linear statistic: g = s/b is optimal
    g_opt = np.exp(x_num - 0.5)
    z_opt = linear_statistic_z(g_opt, w_num, np.exp(x_den - 0.5), np.ones_like(x_den))
    z_sub = linear_statistic_z(np.ones_like(x_num), w_num, np.ones_like(x_den), np.ones_like(x_den))
    assert z_opt > z_sub


def test_end_to_end_synthetic_ratio_recovery(tmp_path: Path) -> None:
    """Train a 2-member ensemble on a Gaussian toy with analytic densities; check recovered ratios."""
    torch.set_num_threads(2)
    train, val, cal_split, test = (_synthetic_split(n, s) for n, s in (("tr", 11), ("va", 12), ("ca", 13), ("te", 14)))
    cfg = ModelConfig(embed_dim=16, jet_hidden_dim=16, jet_num_heads=2, jet_num_layers=1, event_hidden_dim=32, event_num_blocks=1)
    dev = torch.device("cpu")
    members = []
    for seed in (0, 1):
        net, hist = train_ratio_member(train, val, cfg, dev, epochs=12, batches_per_epoch=40, batch_size=600, lr=2e-3, patience=4, n_val_per_class=1500, seed=seed)
        assert hist["val"][-1] < hist["val"][0]
        members.append(net)
    est = RatioEstimator(CLASSES, W_HH, dict(B_Y))
    ens = ReferenceRatioEnsemble(cfg, 3, 2, est, members, Calibration.identity(len(CLASSES)))

    tg = pool_targets(cal_split)
    lp = {p: ens.member_log_probs(pool.jet_features, pool.jet_mask, pool.evt_features, dev) for p, pool in cal_split.processes.items()}
    order = list(cal_split.processes)
    lp_all = np.concatenate([lp[p].mean(axis=0) for p in order])
    y_all = np.concatenate([tg[p][1] for p in order])
    u_all = np.concatenate([tg[p][0] for p in order])
    ens.calibration = fit_calibration(lp_all, y_all, u_all, "temp_bias")

    ens.save(tmp_path / "ref.pt")
    ens2 = ReferenceRatioEnsemble.load(tmp_path / "ref.pt")
    evt = np.concatenate([test.processes[p].evt_features for p in ("HH", "top", "DYbb")])
    jf = np.concatenate([test.processes[p].jet_features for p in ("HH", "top", "DYbb")])
    jm = np.ones(jf.shape[:2], dtype=bool)
    logf = ens2.log_f(jf, jm, evt, dev)
    np.testing.assert_allclose(logf, ens.log_f(jf, jm, evt, dev), atol=1e-5)

    lnf = _true_lnf(evt.astype(np.float64))
    true_lsb = est.log_s_over_b(lnf, 1.0)
    got_lsb = est.log_s_over_b(logf, 1.0)
    bulk = (true_lsb > np.quantile(true_lsb, 0.02)) & (true_lsb < np.quantile(true_lsb, 0.98))
    assert np.corrcoef(true_lsb[bulk], got_lsb[bulk])[0, 1] > 0.97
    assert np.sqrt(np.mean((true_lsb - got_lsb)[bulk] ** 2)) < 0.35
    # kl direction: ln f_kl0 / f_kl2 is linear in x0 with slope -1.6
    d_true = lnf[:, 1] - lnf[:, 2]
    d_got = logf[:, 1] - logf[:, 2]
    assert np.corrcoef(d_true[bulk], d_got[bulk])[0, 1] > 0.9
    # adapter returns ln p_s/p_b
    sc = ens2.scorer(kl=1.0).score_arrays(jf, jm, evt, dev)
    np.testing.assert_allclose(sc, est.log_ps_over_pb(logf, 1.0), atol=1e-4)
    # sum rule on test MC: int b * (s/b) = S
    w_b = np.concatenate([test.processes[p].weights[:, 0] for p in BKG])
    evt_b = np.concatenate([test.processes[p].evt_features for p in BKG])
    jf_b = np.concatenate([test.processes[p].jet_features for p in BKG])
    lf_b = ens2.log_f(jf_b, np.ones(jf_b.shape[:2], dtype=bool), evt_b, dev)
    assert float(w_b @ np.exp(est.log_s_over_b(lf_b, 1.0))) / est.signal_yield(1.0) == pytest.approx(1.0, abs=0.15)
    assert logsumexp(logf, axis=1) == pytest.approx(0.0, abs=1e-9)


def test_symmetry_augmenter_preserves_invariants() -> None:
    from pairs_bbtautau.data import JET_FEATURE_NAMES, FeatureStats

    rng = np.random.default_rng(4)
    n, j = 500, 5
    ix = {nm: i for i, nm in enumerate(JET_FEATURE_NAMES)}
    pt, eta, phi = rng.uniform(20, 200, (n, j)), rng.normal(size=(n, j)), rng.uniform(-np.pi, np.pi, (n, j))
    raw = np.zeros((n, j, len(JET_FEATURE_NAMES)))
    raw[..., 0] = rng.integers(0, 2, (n, j))
    raw[..., ix["log_pt"]] = np.log(pt / 50)
    raw[..., ix["eta"]], raw[..., ix["cos_phi"]], raw[..., ix["sin_phi"]] = eta, np.cos(phi), np.sin(phi)
    raw[..., ix["log_p"]] = np.log(pt * np.cosh(eta) / 50)
    raw[..., ix["px_scaled"]], raw[..., ix["py_scaled"]] = pt * np.cos(phi) / 100, pt * np.sin(phi) / 100
    raw[..., ix["pz_scaled"]] = pt * np.sinh(eta) / 100
    mean, std = raw.reshape(-1, raw.shape[-1]).mean(0), raw.reshape(-1, raw.shape[-1]).std(0)
    mean[:3], std[:3] = 0.0, 1.0
    stats = FeatureStats(mean.astype(np.float32), std.astype(np.float32), np.zeros(2, np.float32), np.ones(2, np.float32))
    x = ((raw - mean) / std).astype(np.float32)
    y = stats.augment(x, np.ones((n, j), dtype=bool), rng).astype(np.float64) * std + mean
    for nm in ("btagged", "log_pt", "log_p"):
        np.testing.assert_allclose(y[..., ix[nm]], raw[..., ix[nm]], atol=1e-4)
    np.testing.assert_allclose(y[..., ix["cos_phi"]] ** 2 + y[..., ix["sin_phi"]] ** 2, 1.0, atol=1e-4)
    pt_new = np.hypot(y[..., ix["px_scaled"]], y[..., ix["py_scaled"]]) * 100
    np.testing.assert_allclose(pt_new, pt, rtol=1e-4)
    np.testing.assert_allclose(y[..., ix["px_scaled"]] * 100, pt * y[..., ix["cos_phi"]], rtol=1e-3, atol=1e-3)
    # one rotation angle and one flip per event: pairwise dphi and eta*eta products preserved
    dphi = lambda a: np.angle(np.exp(1j * (np.arctan2(a[..., ix["sin_phi"]], a[..., ix["cos_phi"]])[:, :1] - np.arctan2(a[..., ix["sin_phi"]], a[..., ix["cos_phi"]]))))  # noqa: E731
    np.testing.assert_allclose(dphi(y), dphi(raw), atol=1e-3)
    np.testing.assert_allclose(y[..., ix["eta"]] * y[:, :1, ix["eta"]], raw[..., ix["eta"]] * raw[:, :1, ix["eta"]], atol=1e-3)
    np.testing.assert_allclose(y[..., ix["eta"]] * y[..., ix["pz_scaled"]], raw[..., ix["eta"]] * raw[..., ix["pz_scaled"]], atol=1e-3)
    assert np.abs(y[..., ix["cos_phi"]] - raw[..., ix["cos_phi"]]).max() > 0.5


def test_prior_marginal_estimators() -> None:
    """kl="prior" and psi="prior" equal the explicit prior averages of s(x; kl) and b(x; psi)."""
    rng = np.random.default_rng(11)
    lnf = rng.normal(scale=1.5, size=(400, len(CLASSES)))
    logf = log_softmax(lnf, axis=1)
    sig = {"top": 0.5, "DYbb": 0.3, "ZH": 0.0, "HH": 0.06}
    est = RatioEstimator(CLASSES, W_HH, dict(B_Y), kl_prior=(-5.0, 10.0), log_sigmas=sig)
    # kl: dense numerical average of c_j(kl) over U(-5, 10)
    grid = np.linspace(-5.0, 10.0, 20001)
    c_num = np.trapezoid(np.array([hh_reweight_coefficients(k) for k in grid]), grid, axis=0) / 15.0
    np.testing.assert_allclose(est.kl_coefficients("prior"), c_num, rtol=1e-7, atol=1e-9)
    s_avg = np.exp(lnf[:, :3]) @ (c_num * W_HH)
    # psi: Monte Carlo average of b(x; psi) over log-normal rates
    u = rng.normal(size=(200000, len(BKG))) * np.array([sig[p] for p in BKG])
    e_psi = np.exp(u).mean(axis=0)
    np.testing.assert_allclose(est._psi_vec("prior"), np.exp(0.5 * np.array([sig[p] for p in BKG]) ** 2), rtol=1e-12)
    np.testing.assert_allclose(est._psi_vec("prior"), e_psi, rtol=5e-3)
    b_avg = np.exp(lnf[:, 3:]) @ (est._psi_vec("prior") * np.array([B_Y[p] for p in BKG]))
    ok = s_avg > 1e-6 * (np.exp(lnf[:, :3]) @ np.abs(c_num * W_HH))  # random f_j can make s < 0 (floored)
    assert ok.mean() > 0.3
    np.testing.assert_allclose(est.log_s_over_b(logf, "prior", "prior")[ok], np.log(s_avg[ok] / b_avg[ok]), atol=1e-9)
    assert est.signal_yield("prior") == pytest.approx(float(c_num @ W_HH), rel=1e-7)
    with pytest.raises(ValueError):
        _estimator().kl_coefficients("prior")


def _p3_raw(rng: np.random.Generator, n: int, j: int = 5) -> tuple[np.ndarray, np.ndarray]:
    pt, eta, phi = rng.uniform(20, 200, (n, j)), rng.normal(size=(n, j)), rng.uniform(-np.pi, np.pi, (n, j))
    raw = np.zeros((n, j, 6), dtype=np.float32)
    raw[..., 0], raw[..., 2] = rng.integers(0, 2, (n, j)), rng.integers(0, 2, (n, j))
    raw[..., 3], raw[..., 4], raw[..., 5] = pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)
    mask = np.ones((n, j), dtype=bool)
    mask[:, -1] = rng.random(n) < 0.5
    raw[~mask] = 0.0
    return raw, mask


def test_p3_whitening_and_augmenter() -> None:
    """p3 whitening has zero shift and a shared transverse scale, so rotations/flips act exactly."""
    from pairs_bbtautau.data import fit_feature_stats, raw_jet_features

    rng = np.random.default_rng(5)
    raw, mask = _p3_raw(rng, 800)
    jf_raw = raw_jet_features(raw, mask, "p3")
    stats = fit_feature_stats(jf_raw[mask], rng.uniform(100, 900, (800, 3)), "p3")
    assert stats.mode == "p3"
    np.testing.assert_array_equal(stats.jet_mean, 0.0)
    assert stats.jet_std[3] == stats.jet_std[4] and stats.jet_std[5] > 0
    np.testing.assert_array_equal(stats.jet_std[:3], 1.0)
    x = (jf_raw / stats.jet_std * mask[..., None]).astype(np.float32)
    y = stats.augment(x, mask, rng).astype(np.float64) * stats.jet_std
    np.testing.assert_array_equal(y[..., :3], jf_raw[..., :3])
    np.testing.assert_allclose(np.hypot(y[..., 3], y[..., 4]), np.hypot(jf_raw[..., 3], jf_raw[..., 4]), rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(np.abs(y[..., 5]), np.abs(jf_raw[..., 5]), rtol=1e-5, atol=1e-3)
    assert np.all(y[~mask] == 0.0)  # padding stays zero
    # one rotation and one flip per event: all pairwise p_i . p_k (hence every pair mass) preserved
    dot = lambda a: np.einsum("nic,nkc->nik", a[..., 3:6], a[..., 3:6])  # noqa: E731
    np.testing.assert_allclose(dot(y), dot(jf_raw.astype(np.float64)), rtol=1e-4, atol=0.5)
    assert np.abs(y[..., 3] - jf_raw[..., 3]).max() > 50


def test_ensemble_p3_self_featurisation(tmp_path: Path) -> None:
    """A p3 ensemble scores pools built in any mode from their raw events; stats and priors round-trip."""
    from pairs_bbtautau.data import fit_feature_stats, raw_jet_features
    from pairs_bbtautau.reference_ratio import MulticlassRatioNet

    rng = np.random.default_rng(6)
    raw, mask = _p3_raw(rng, 64)
    masses = rng.uniform(100, 900, (64, 3))
    inv = np.zeros((64, 16), np.float32)
    inv[:, 1:4] = masses / np.array([300.0, 125.0, 100.0])
    stats = fit_feature_stats(raw_jet_features(raw, mask, "p3")[mask], masses, "p3")
    cfg = ModelConfig(jet_hidden_dim=16, jet_num_heads=2, jet_num_layers=1, event_hidden_dim=16, event_num_blocks=1)
    torch.manual_seed(0)
    nets = [MulticlassRatioNet(6, 3, cfg, len(CLASSES)).eval() for _ in range(2)]
    est = RatioEstimator(CLASSES, W_HH, dict(B_Y), kl_prior=(-5.0, 10.0), log_sigmas={"top": 0.5})
    ens = ReferenceRatioEnsemble(cfg, 6, 3, est, nets, Calibration.identity(len(CLASSES)), stats=stats)
    legacy_pool = SplitProcessPool(  # features of another mode (dims 11/16), as PAIRS splits have
        name="x", jet_features=np.zeros((64, 5, 11), np.float32), jet_mask=mask,
        evt_features=np.zeros((64, 16), np.float32), raw_jets=raw, weights=np.ones((64, 1)), invariants=inv,
    )
    dev = torch.device("cpu")
    jf, jm, ef = ens.pool_features(legacy_pool)
    np.testing.assert_allclose(jf, raw / stats.jet_std * mask[..., None], rtol=1e-6)
    np.testing.assert_allclose(ef, (masses - stats.evt_mean) / stats.evt_std, rtol=1e-4, atol=1e-4)
    with pytest.raises(ValueError):
        ens.member_log_probs(legacy_pool.jet_features, mask, legacy_pool.evt_features, dev)
    s1 = ens.scorer(kl="prior", psi="prior").score_pool(legacy_pool, dev)
    ens.save(tmp_path / "e.pt")
    ens2 = ReferenceRatioEnsemble.load(tmp_path / "e.pt")
    assert ens2.input_mode == "p3" and ens2.estimator.kl_prior == (-5.0, 10.0)
    assert ens2.estimator.log_sigmas == {"top": 0.5}
    np.testing.assert_allclose(ens2.scorer(kl="prior", psi="prior").score_pool(legacy_pool, dev), s1, rtol=1e-5, atol=1e-5)


def test_merge_edges_for_mc_stat() -> None:
    from pairs_bbtautau.reference_ratio import merge_edges_for_mc_stat

    rng = np.random.default_rng(3)
    v = rng.normal(size=20_000)
    w = np.ones_like(v)
    edges = np.linspace(-6.0, 6.0, 49)
    merged = merge_edges_for_mc_stat(v, w, edges, 0.2)
    assert merged[0] == edges[0] and merged[-1] == edges[-1]
    assert set(merged) <= set(edges)
    p = np.histogram(v, bins=merged, weights=w)[0]
    p2 = np.histogram(v, bins=merged, weights=w**2)[0]
    assert np.all(p > 0) and np.all(np.sqrt(p2) <= 0.2 * p + 1e-12)  # unit weights: >= 25 events per bin
    # the well-populated core is untouched
    core = edges[(edges > -2.0) & (edges < 2.0)]
    assert set(core) <= set(merged)
    assert np.array_equal(merge_edges_for_mc_stat(v, w, edges, None), edges)
