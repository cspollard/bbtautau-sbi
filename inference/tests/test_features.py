"""Tests for the single event -> network-input path (``features.py``, ``physics.EventSource``)."""

from __future__ import annotations

import numpy as np
import pytest

from pairs_bbtautau.config import DataConfig
from pairs_bbtautau.data import ProcessData, build_splits
from pairs_bbtautau.features import (
    EVENT_FEATURE_NAMES,
    DetectorResponse,
    EventBatch,
    EventFeaturizer,
    compute_event_invariants,
    masses_from_invariants,
    select_2b2tau,
)
from pairs_bbtautau.physics import EventSource, ProcessSampler, compute_hh_weights

J = 7  # stored jet slots


def _events(rng: np.random.Generator, n: int, extra_max: int = 3, mass_shift: float = 0.0) -> ProcessData:
    """Selected events: 2 b + 2 tau + 0..extra_max other jets, pT-sorted, with exact invariants."""
    n_jets = 4 + rng.integers(0, extra_max + 1, n)
    raw = np.zeros((n, J, 6), dtype=np.float32)
    mask = np.arange(J)[None, :] < n_jets[:, None]
    pt = rng.uniform(20.0, 150.0, (n, J)) * (1.0 + mass_shift)
    eta, phi = rng.normal(0.0, 1.2, (n, J)), rng.uniform(-np.pi, np.pi, (n, J))
    raw[..., 3], raw[..., 4], raw[..., 5] = pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)
    for i in range(n):
        slots = rng.permutation(n_jets[i])
        raw[i, slots[:2], 0] = 1.0  # b
        raw[i, slots[2:4], 2] = 1.0  # tau
        if n_jets[i] > 4:
            raw[i, slots[4:], 1] = rng.integers(0, 2, n_jets[i] - 4)  # c-tag bits on the rest
    raw[~mask] = 0.0
    order = np.argsort(-np.where(mask, np.hypot(raw[..., 3], raw[..., 4]), -1.0), axis=1)
    raw = np.take_along_axis(raw, order[..., None], axis=1)
    is_b, is_tau, ok = select_2b2tau(raw, mask)
    assert ok.all()
    inv = compute_event_invariants(raw[..., 3:6].astype(np.float64), is_b, is_tau, n_jets)[0]
    return ProcessData("x", raw, mask, inv, np.ones((n, 1)), n, n)


def _splits(mode: str, seed: int = 0, n: int = 1500, smear: bool = False):
    rng = np.random.default_rng(seed)
    top = _events(rng, n)
    top.name, top.weights = "top", rng.uniform(0.5, 1.5, (n, 1))
    hh = _events(rng, n, mass_shift=0.3)
    hh.name = "HH"
    hh.weights = np.abs(rng.normal(1.0, 0.3, (n, 3)))
    cfg = DataConfig(backgrounds=("top",), signal="HH", lumi_pb_inv=1.0, max_jets=J, input_features=mode,
                     detector_smearing=smear)
    return build_splits({"top": top, "HH": hh}, cfg)


@pytest.mark.parametrize("mode", ["p3", "legacy"])
def test_pool_features_equal_featurizer_of_raw_events(mode: str) -> None:
    splits, fz = _splits(mode)
    assert fz.mode == mode and (fz.jet_dim, fz.evt_dim) == ({"p3": (6, 3), "legacy": (11, 16)}[mode])
    for split in splits.values():
        for pool in split.processes.values():
            assert pool.featurizer is fz
            jf, jm, ef = fz(pool.events())
            np.testing.assert_array_equal(jf, pool.jet_features)
            np.testing.assert_array_equal(ef, pool.evt_features)
            assert np.all(jf[~jm] == 0.0)  # padding exactly zero
            # recomputing the invariants from the stored jets reproduces them (no truncation here)
            rebuilt, ok = EventBatch.from_jets(pool.raw_jets, pool.jet_mask)
            assert ok.all()
            np.testing.assert_allclose(rebuilt.invariants, pool.invariants, rtol=1e-5, atol=1e-5)
            # an identity shift changes nothing
            same, ok = pool.events().shifted(1.0, 1.0, 0.0)
            assert ok.all()
            np.testing.assert_allclose(same.invariants, pool.invariants, rtol=1e-5, atol=1e-5)


def test_pool_inputs_rebuild_for_another_featurizer_and_roundtrip() -> None:
    splits, fz_p3 = _splits("p3")
    _, fz_leg = _splits("legacy")
    pool = splits["test"].processes["top"]
    assert fz_p3.same_as(EventFeaturizer.from_dict(fz_p3.to_dict()))
    assert not fz_p3.same_as(fz_leg) and not fz_p3.same_as(None)
    old = fz_leg.to_dict()
    del old["mode"]  # checkpoints from before input modes load as legacy
    assert EventFeaturizer.from_dict(old).mode == "legacy"
    jf, jm, ef = fz_leg.pool_inputs(pool)  # legacy inputs from a p3 pool: rebuilt from raw events
    assert jf.shape[-1] == 11 and ef.shape[-1] == 16
    jf2, _, ef2 = fz_leg(pool.events())
    np.testing.assert_array_equal(jf, jf2)
    np.testing.assert_array_equal(ef, ef2)
    idx = np.array([3, 1, 4, 1, 5])
    np.testing.assert_array_equal(fz_p3.pool_inputs(pool, idx)[0], pool.jet_features[idx])
    np.testing.assert_allclose(pool.masses, masses_from_invariants(pool.invariants))


@pytest.mark.parametrize("mode", ["p3", "legacy"])
def test_augmentation_is_an_exact_symmetry(mode: str) -> None:
    """Rotated/flipped jets have the same invariants (so identical event features); jets do change."""
    splits, fz = _splits(mode)
    pool = splits["train_s1"].processes["HH"]
    rng = np.random.default_rng(1)
    jf_aug, jm, ef_aug = fz.pool_inputs(pool, None, rng)
    np.testing.assert_array_equal(ef_aug, pool.evt_features)
    assert np.all(jf_aug[~jm] == 0.0)
    assert np.abs(jf_aug - pool.jet_features).max() > 0.5
    # undo the standardisation (p3 columns are the raw momenta) and recompute the invariants
    ev = pool.events()
    raw = ev.raw_jets.copy()
    if mode == "p3":
        raw[..., 3:6] = (jf_aug[..., 3:6] * fz.jet_std[3:6] + fz.jet_mean[3:6]) * jm[..., None]
    else:
        ix = {"px_scaled": 8, "py_scaled": 9, "pz_scaled": 10}
        for k, (c, scale) in enumerate([(ix["px_scaled"], 100.0), (ix["py_scaled"], 100.0), (ix["pz_scaled"], 100.0)]):
            raw[..., 3 + k] = (jf_aug[..., c] * fz.jet_std[c] + fz.jet_mean[c]) * scale * jm
    n_jets = np.rint(ev.invariants[:, EVENT_FEATURE_NAMES.index("n_jets_scaled")] * 5.0)
    rebuilt, ok = EventBatch.from_jets(raw, jm, n_jets)
    assert ok.all()
    np.testing.assert_allclose(rebuilt.invariants, ev.invariants, rtol=2e-3, atol=2e-3)


def test_shift_scales_masses_and_reselects() -> None:
    splits, fz = _splits("p3")
    pool = splits["val"].processes["top"]
    ev = pool.events()
    up, ok = ev.shifted(1.05, 1.05, 0.0)  # common scale: every mass scales exactly
    assert ok.all()
    np.testing.assert_allclose(up.masses, 1.05 * ev.masses, rtol=1e-4)
    jes, _ = ev.shifted(1.05, 1.0, 0.0)  # b-jets only: m_tt unchanged, m_bb scales
    np.testing.assert_allclose(jes.masses[:, 2], ev.masses[:, 2], rtol=1e-5)
    np.testing.assert_allclose(jes.masses[:, 1], 1.05 * ev.masses[:, 1], rtol=1e-4)
    # n_jets is carried through shifts from the selection-level invariants
    k = EVENT_FEATURE_NAMES.index("n_jets_scaled")
    np.testing.assert_array_equal(up.invariants[:, k], ev.invariants[:, k])
    # an event whose tau tag is dropped fails the re-selection and gets zero invariants
    bad = EventBatch(ev.raw_jets.copy(), ev.jet_mask, ev.invariants)
    bad.raw_jets[0, :, 2] = 0.0
    out, ok = bad.shifted(1.0, 1.0, 0.0)
    assert not ok[0] and ok[1:].all() and np.all(out.invariants[0] == 0.0)


def test_event_source_draws_follow_weights() -> None:
    splits, _ = _splits("p3", n=400)
    split = splits["train_s1"]
    src = EventSource(split, hh_k_factor=2.0)
    rng = np.random.default_rng(2)
    n_draw = 400_000
    for proc, kl in (("top", 1.0), ("HH", 1.0), ("HH", 2.7)):
        w = src.weights(proc, kl)
        if proc == "HH":
            np.testing.assert_allclose(w, compute_hh_weights(split.processes["HH"].weights * 2.0, 1.0, kl))
        counts = np.bincount(src.draw_indices(proc, n_draw, rng, kl=kl), minlength=len(w))
        pos = w > 0
        assert np.all(counts[~pos] == 0)  # clamped (negative) weights are never drawn
        expect = n_draw * w[pos] / w.sum()
        chi2 = float(((counts[pos] - expect) ** 2 / expect).sum())
        assert chi2 / pos.sum() < 1.3  # ~1 for a correct sampler
    jf, jm, ef, idx = src.draw("top", 50, rng)
    np.testing.assert_array_equal(jf, split.processes["top"].jet_features[idx])
    jf_s, _, ef_s, ok = src.inputs("top", idx, rng, shift=(np.ones(50), np.ones(50), np.zeros(50)))
    assert ok.all()
    np.testing.assert_allclose(jf_s, jf, atol=1e-6)
    np.testing.assert_allclose(ef_s, ef, rtol=1e-4, atol=1e-4)
    with pytest.raises(ValueError):
        EventSource(split, augment=True).inputs("top", idx)  # augmentation needs an rng


def test_process_sampler_augmentation_keeps_event_features() -> None:
    splits, _ = _splits("p3", n=600)
    split = splits["train_s1"]
    theta = np.tile([[2.0, 1.0]], (64, 1))
    sizes = np.full(64, 2)
    sampler = ProcessSampler(split, augment=True)
    assert sampler.source.augment and sampler.feature_stats is split.processes["top"].featurizer
    jf, jm, ef = (t.numpy() for t in sampler.sample_small_sets_batch(theta, sizes, np.random.default_rng(7)))
    assert jf.shape[:3] == jm.shape and jf.shape[-1] == 6 and ef.shape[-1] == 3
    assert np.all(jf[~jm] == 0.0)
    # every drawn event's (exact, rotation-invariant) event features are a row of some pool,
    # while its jets are (almost surely) not the cached, un-augmented ones
    rows = np.concatenate([p.evt_features for p in split.processes.values()])
    cached_jets = np.concatenate([p.jet_features for p in split.processes.values()])
    n_new = 0
    for e, j in zip(ef.reshape(-1, 3), jf.reshape(-1, *jf.shape[2:])):
        hit = np.flatnonzero(np.all(rows == e, axis=1))
        assert hit.size >= 1
        n_new += not any(np.array_equal(cached_jets[h], j) for h in hit)
    assert n_new == ef.shape[0] * ef.shape[1]


def test_shape_prior_draws_and_marginal_split() -> None:
    from pairs_bbtautau.features import ShapePrior
    from pairs_bbtautau.physics import shape_marginal_split

    splits, fz = _splits("p3", n=500)
    prior = ShapePrior(0.05, 0.05, 0.0)
    jes, tes, jer = prior.sample(200_000, np.random.default_rng(0))
    assert abs(np.log(jes).std() - 0.05) < 1e-3 and abs(np.log(tes).std() - 0.05) < 1e-3 and np.all(jer == 0.0)

    split = splits["test"]
    marg = shape_marginal_split(split, prior, seed=3)
    for name, pool in split.processes.items():
        mp = marg.processes[name]
        assert mp.featurizer is fz and mp.num_events == pool.num_events
        np.testing.assert_array_equal(mp.weights, pool.weights)  # every synthetic event passes
        jf, _, ef = fz(mp.events())
        np.testing.assert_array_equal(jf, mp.jet_features)  # cached features are of the shifted events
        np.testing.assert_array_equal(ef, mp.evt_features)
        r = mp.masses[:, 0] / pool.masses[:, 0]
        assert 0.01 < np.log(r).std() < 0.2  # masses moved by a few per cent
    assert shape_marginal_split(split, prior, seed=3).processes["top"].evt_features.tobytes() == marg.processes["top"].evt_features.tobytes()

    src = EventSource(splits["train_s1"], shape_prior=prior)
    rng = np.random.default_rng(4)
    jf, jm, ef, idx = src.draw("HH", 3000, rng)
    pool = splits["train_s1"].processes["HH"]
    assert np.abs(jf - pool.jet_features[idx]).max() > 0.01  # shifted, not cached
    # the event features are the masses of the shifted jets: m_bb / m_bb(nominal) = the event's jes
    m_bb = ef[:, 1] * fz.evt_std[1] + fz.evt_mean[1]
    ratio = m_bb / pool.masses[idx, 1]
    assert 0.02 < np.log(ratio).std() < 0.08
    pt_ratio = np.hypot(jf[..., 3], jf[..., 4]) / np.maximum(np.hypot(pool.jet_features[idx, :, 3], pool.jet_features[idx, :, 4]), 1e-9)
    b_jet = pool.raw_jets[idx, :, 0] == 1.0
    np.testing.assert_allclose(np.log(ratio), np.log(pt_ratio[b_jet].reshape(-1, 2)[:, 0]), atol=1e-4)


def test_detector_response_resolution_and_smearing() -> None:
    r = DetectorResponse()
    res = r.resolution(np.array([50.0, 100.0, 30.0, 100.0]), np.array([False, False, True, True]))
    assert np.allclose(res, [0.137, 0.099, 0.117, 0.072], atol=2e-3)
    ev = _events(np.random.default_rng(3), 4000)
    batch = EventBatch(ev.raw_jets, ev.jet_mask, ev.evt_invariants)
    sm, ok = r.apply(batch, r.rng_for("HH"))
    assert ok.all()
    # tags, mask and directions unchanged; padding zero; momenta changed
    assert np.array_equal(sm.raw_jets[..., :3], batch.raw_jets[..., :3]) and np.array_equal(sm.jet_mask, batch.jet_mask)
    assert np.all(sm.raw_jets[~batch.jet_mask] == 0.0)
    m = batch.jet_mask
    u0 = batch.raw_jets[..., 3:6][m] / np.linalg.norm(batch.raw_jets[..., 3:6][m], axis=-1, keepdims=True)
    u1 = sm.raw_jets[..., 3:6][m] / np.linalg.norm(sm.raw_jets[..., 3:6][m], axis=-1, keepdims=True)
    assert np.allclose(u0, u1, atol=1e-5)
    # per-jet relative pT spread matches the resolution
    pt0, pt1 = (np.hypot(b.raw_jets[..., 3], b.raw_jets[..., 4])[m] for b in (batch, sm))
    is_tau = (batch.raw_jets[..., 2] == 1.0)[m]
    pull = (pt1 / pt0 - 1.0) / r.resolution(pt0, is_tau)
    assert abs(pull.mean()) < 0.03 and abs(pull.std() - 1.0) < 0.03
    # invariants recomputed consistently; deterministic per process; n_jets kept
    ref, _ = EventBatch.from_jets(sm.raw_jets, sm.jet_mask, np.rint(batch.invariants[:, 11] * 5.0))
    assert np.allclose(ref.invariants, sm.invariants)
    assert np.array_equal(r.apply(batch, r.rng_for("HH"))[0].raw_jets, sm.raw_jets)
    assert not np.array_equal(r.apply(batch, r.rng_for("top"))[0].raw_jets, sm.raw_jets)
    assert DetectorResponse.from_dict(r.to_dict()) == r and DetectorResponse.from_dict(None) is None


def test_detector_smearing_in_splits_and_featurizer() -> None:
    plain, fz0 = _splits("p3")
    smeared, fz1 = _splits("p3", smear=True)
    assert fz0.response is None and fz1.response == DetectorResponse()
    assert not fz1.same_as(fz0) and fz1.same_as(EventFeaturizer.from_dict(fz1.to_dict()))
    p0, p1 = plain["test"].processes["HH"], smeared["test"].processes["HH"]
    # same events (same split permutation), smeared momenta; cached features = featurizer(events)
    assert np.array_equal(p0.raw_jets[..., :3], p1.raw_jets[..., :3])
    assert not np.allclose(p0.raw_jets[..., 3:], p1.raw_jets[..., 3:])
    jf, _, ef = fz1(p1.events())
    assert np.allclose(jf, p1.jet_features) and np.allclose(ef, p1.evt_features)
    assert np.allclose(fz1.pool_inputs(p1)[0], p1.jet_features)
    # rebuilding inputs from pools made with another response is refused
    with pytest.raises(ValueError, match="detector response"):
        fz1.pool_inputs(p0)
    with pytest.raises(ValueError, match="detector response"):
        fz0.pool_inputs(p1)
