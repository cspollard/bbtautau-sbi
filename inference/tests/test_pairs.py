"""Unit and integration tests for PAIRS bb-tautau inference."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from pairs_bbtautau.config import DataConfig, ModelConfig, PairsConfig, PriorConfig, TrainConfig
from pairs_bbtautau.data import FeatureStats, ProcessData, build_splits, parse_and_select_process
from pairs_bbtautau.metrics import (
    calibrate_discovery_significance,
    compute_empirical_coverage_1d,
    compute_empirical_coverage_2d_hpd,
    compute_mu_upper_limits_and_q0,
    evaluate_stage3_model,
)
from pairs_bbtautau.models import ConditionalSplineFlow2D, PairsModel, _rational_quadratic_spline
from pairs_bbtautau.physics import (
    ProcessSampler,
    TiltedMuPrior,
    UniformPrior2D,
    VectorizedAggregateSampler,
    compute_hh_weights,
    mu_tilt_log_weight,
)
from pairs_bbtautau.stages import load_checkpoint, run_stage2, save_checkpoint, train_stage1, train_stage3


def test_quadratic_kappa_lambda_reweighting_exact_points():
    rng = np.random.default_rng(7)
    # Physical matrix-element-squared parameterization: w(kl) = |a + b * kl|^2 >= 0
    a = rng.normal(0.0, 0.05, size=50) + 1j * rng.normal(0.0, 0.05, size=50)
    b = rng.normal(0.0, 0.02, size=50) + 1j * rng.normal(0.0, 0.02, size=50)
    w_kl0 = np.abs(a) ** 2
    w_nom = np.abs(a + b) ** 2
    w_kl2 = np.abs(a + 2.0 * b) ** 2
    w = np.stack([w_nom, w_kl0, w_kl2], axis=-1)

    # Exact values at kappa_lambda in {0, 1, 2} for mu_HH = 1
    np.testing.assert_allclose(compute_hh_weights(w, 1.0, 0.0), w[:, 1], rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(compute_hh_weights(w, 1.0, 1.0), w[:, 0], rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(compute_hh_weights(w, 1.0, 2.0), w[:, 2], rtol=1e-12, atol=1e-15)

    # Exact quadratic recovery and mu_HH linearity across arbitrary kappa_lambda
    for kl in (-5.0, -2.5, 0.4, 3.7, 5.3, 10.0):
        expected = 2.5 * (np.abs(a + kl * b) ** 2)
        out = compute_hh_weights(w, 2.5, kl, clamp_negative=False)
        assert np.all(out >= -1e-16)
        np.testing.assert_allclose(out, expected, rtol=1e-10, atol=1e-14)
        np.testing.assert_allclose(compute_hh_weights(w, 2.5, kl, clamp_negative=True), expected, rtol=1e-10, atol=1e-14)


def test_csv_weight_columns_selected_by_header_name(tmp_path: Path):
    """HH weights are read by column name and mapped onto the (kl=1, 0, 2) basis, whatever
    the nominal kappa_lambda or column order (e.g. a kl=5 sample reweighted to kl0, kl2, kl1, kl10)."""
    jets = [
        ("1,1,0", "60.0,0.0,0.0"),
        ("1,1,0", "-40.0,30.0,20.0"),
        ("0,0,1", "0.0,50.0,10.0"),
        ("0,0,1", "0.0,-45.0,-10.0"),
    ]
    # Per-event weights quadratic in kl: w(kl) = a + b kl + c kl^2
    coeffs = [(0.3, -0.2, 0.05), (0.1, 0.4, 0.02)]
    w = lambda abc, kl: abc[0] + abc[1] * kl + abc[2] * kl**2  # noqa: E731
    order = [5.0, 0.0, 2.0, 1.0, 10.0]  # nominal kl=5 first, as tautaujets.cc writes it

    header = "eventnumber,btagged,ctagged,tautagged,px,py,pz," + ",".join(
        ["weight_kl5", "weight_kl0", "weight_kl2", "weight_kl1", "weight_kl10"]
    )
    rows = [header]
    for ev, abc in enumerate(coeffs):
        wstr = ",".join(f"{w(abc, k):.12g}" for k in order)
        rows += [f"{ev},{tags},{p},{wstr}" for tags, p in jets]
    csv_path = tmp_path / "HH.csv"
    csv_path.write_text("\n".join(rows) + "\n")

    proc = parse_and_select_process(csv_path, name="HH", max_jets=8, lumi_pb_inv=2.0)
    expected = np.array([[w(abc, k) for k in (1.0, 0.0, 2.0)] for abc in coeffs]) * 2.0 / 2
    np.testing.assert_allclose(proc.weights, expected, rtol=1e-9)

    # Same physics with columns shuffled and no kl=1 point: Lagrange mapping from (5, 0, 10).
    header2 = "eventnumber,btagged,ctagged,tautagged,px,py,pz,weight_kl10,weight_kl5,weight_kl0"
    rows2 = [header2]
    for ev, abc in enumerate(coeffs):
        wstr = ",".join(f"{w(abc, k):.12g}" for k in (10.0, 5.0, 0.0))
        rows2 += [f"{ev},{tags},{p},{wstr}" for tags, p in jets]
    csv2 = tmp_path / "HH2.csv"
    csv2.write_text("\n".join(rows2) + "\n")
    proc2 = parse_and_select_process(csv2, name="HH", max_jets=8, lumi_pb_inv=2.0)
    np.testing.assert_allclose(proc2.weights, expected, rtol=1e-9)


def test_csv_selection_and_split_yield_preservation(tmp_path: Path):
    # Create tiny synthetic CSV with 3 events: 1 passes selection, 1 fails m_bb, 1 fails 2b+2tau
    csv_path = tmp_path / "toy.csv"
    rows = [
        "eventnumber,btagged,ctagged,tautagged,px,py,pz,weight_nom",
        # Event 0: 2 b-jets, 2 taus, m_bb ~ 113, m_tt ~ 89, m_bbtt ~ 300 -> PASSES
        "0,1,1,0,60.0,0.0,0.0,0.5",
        "0,1,1,0,-40.0,30.0,20.0,0.5",
        "0,0,0,1,0.0,50.0,10.0,0.5",
        "0,0,0,1,0.0,-45.0,-10.0,0.5",
        # Event 2 (note event 1 skipped as 0-jet): 2 b-jets, 2 taus -> PASSES (no mass-window cut)
        "2,1,1,0,50.0,0.0,0.0,0.5",
        "2,1,1,0,50.0,10.0,0.0,0.5",
        "2,0,0,1,-50.0,50.0,0.0,0.5",
        "2,0,0,1,-50.0,-50.0,0.0,0.5",
        # Event 3: only 1 b-jet -> FAILS
        "3,1,1,0,50.0,0.0,0.0,0.5",
        "3,0,0,1,-50.0,50.0,0.0,0.5",
        "3,0,0,1,-50.0,-50.0,0.0,0.5",
    ]
    csv_path.write_text("\n".join(rows) + "\n")

    proc = parse_and_select_process(csv_path, name="toy", max_jets=8, lumi_pb_inv=100.0)
    assert proc.n_gen == 4  # event numbers 0..3
    assert proc.n_csv_events == 3
    assert proc.num_events == 2
    np.testing.assert_allclose(proc.weights[0, 0], 100.0 * 0.5 / 4.0)

    # Check yield preservation across splits
    rng = np.random.default_rng(11)
    n_syn = 50
    n_tot = proc.num_events * n_syn
    fake_proc = ProcessData(
        name="HH",
        raw_jets=np.tile(proc.raw_jets, (n_syn, 1, 1)),
        jet_mask=np.tile(proc.jet_mask, (n_syn, 1)),
        evt_invariants=np.tile(proc.evt_invariants, (n_syn, 1)),
        weights=rng.uniform(0.1, 1.0, size=(n_tot, 3)),
        n_gen=n_tot,
        n_csv_events=n_tot,
    )
    fake_bkg = ProcessData(
        name="top",
        raw_jets=np.tile(proc.raw_jets, (n_syn, 1, 1)),
        jet_mask=np.tile(proc.jet_mask, (n_syn, 1)),
        evt_invariants=np.tile(proc.evt_invariants, (n_syn, 1)),
        weights=np.full((n_tot, 1), 0.25),
        n_gen=n_tot,
        n_csv_events=n_tot,
    )
    cfg = DataConfig(
        backgrounds=("top",),
        signal="HH",
        stage1_train_frac=0.35,
        stage3_train_frac=0.25,
        val_frac=0.2,
        test_frac=0.2,
    )
    splits, _ = build_splits({"top": fake_bkg, "HH": fake_proc}, cfg)

    expected_bkg_yield = fake_bkg.weights[:, 0].sum()
    for s_name in ("train_s1", "train_s3", "val", "test"):
        np.testing.assert_allclose(
            splits[s_name].processes["top"].weights[:, 0].sum(),
            expected_bkg_yield,
            rtol=1e-6,
        )


def test_rqs_invertibility_and_jacobian_accuracy():
    torch.manual_seed(0)
    b, k = 32, 8
    x = torch.cat(
        [
            torch.linspace(-3.3, 3.3, b - 4),
            torch.tensor([-4.2, -3.5, 3.5, 4.8]),
        ]
    )
    w = torch.randn(b, k)
    h = torch.randn(b, k)
    d = torch.randn(b, k - 1)

    y, ld_fwd = _rational_quadratic_spline(x, w, h, d, inverse=False, tail_bound=3.5)
    x_rec, ld_inv = _rational_quadratic_spline(y, w, h, d, inverse=True, tail_bound=3.5)

    torch.testing.assert_close(x_rec, x, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(ld_fwd + ld_inv, torch.zeros_like(ld_fwd), atol=1e-4, rtol=1e-4)

    # Check finite-difference Jacobian determinant on ConditionalSplineFlow2D
    cfg = ModelConfig(embed_dim=8, flow_num_transforms=4, flow_hidden_dim=32, flow_num_bins=8, context_hidden_dim=32)
    flow = ConditionalSplineFlow2D(cond_in_dim=9, cfg=cfg)
    flow.eval()
    cond = torch.randn(6, 9)
    theta = torch.randn(6, 2) * 1.2

    ctx = flow.context_net(cond)
    z, logabsdet = theta.clone(), torch.zeros(6)
    for t in flow.transforms:
        z, ld = t.forward(z, ctx)
        logabsdet = logabsdet + ld

    # Finite-difference 2x2 Jacobian per sample
    eps = 1e-4
    for i in range(6):
        th_i = theta[i : i + 1]
        c_i = ctx[i : i + 1]

        def fwd_fn(inp: torch.Tensor) -> torch.Tensor:
            out = inp
            for tr in flow.transforms:
                out, _ = tr.forward(out, c_i)
            return out

        j0 = (fwd_fn(th_i + torch.tensor([[eps, 0.0]])) - fwd_fn(th_i - torch.tensor([[eps, 0.0]]))) / (2 * eps)
        j1 = (fwd_fn(th_i + torch.tensor([[0.0, eps]])) - fwd_fn(th_i - torch.tensor([[0.0, eps]]))) / (2 * eps)
        jac = torch.cat([j0, j1], dim=0)
        num_ld = torch.log(torch.abs(torch.linalg.det(jac)))
        assert torch.isclose(logabsdet[i], num_ld, atol=2e-3)

    samples = flow.sample(num_samples=25, cond=cond)
    assert samples.shape == (6, 25, 2)
    lp = flow.log_prob(theta, cond)
    assert lp.shape == (6,)
    assert torch.isfinite(lp).all()


def test_pairs_model_invariances_and_n0_edge_case():
    torch.manual_seed(42)
    cfg = ModelConfig(embed_dim=16, jet_hidden_dim=16, jet_num_heads=2, jet_num_layers=1, event_hidden_dim=32, event_num_blocks=1)
    model = PairsModel(
        jet_feat_dim=11,
        evt_feat_dim=16,
        theta_mean=torch.tensor([5.0, 2.5]),
        theta_std=torch.tensor([2.88675, 4.3301]),
        cfg=cfg,
    )
    model.eval()

    b, max_n, j_max = 4, 3, 6
    jf = torch.randn(b, max_n, j_max, 11)
    jm = torch.zeros(b, max_n, j_max, dtype=torch.bool)
    jm[:, :, :4] = True
    # Corrupt padded jet slots with extreme values -> must not affect embeddings
    jf[~jm] = 9999.0
    ef = torch.randn(b, max_n, 16)
    em = torch.tensor(
        [
            [True, True, False],
            [True, False, False],
            [True, True, True],
            [False, False, False],  # N=0 edge case!
        ],
        dtype=torch.bool,
    )

    t_bar, counts = model.aggregate_sets(jf, jm, ef, em)
    assert torch.equal(counts, torch.tensor([2, 1, 3, 0]))
    assert torch.isfinite(t_bar).all()
    assert torch.allclose(t_bar[3], torch.zeros(16))

    # Jet permutation invariance
    perm_j = torch.randperm(j_max)
    t_bar_jperm, _ = model.aggregate_sets(jf[:, :, perm_j], jm[:, :, perm_j], ef, em)
    torch.testing.assert_close(t_bar, t_bar_jperm, atol=1e-5, rtol=1e-5)

    # Set element permutation invariance
    perm_n = torch.tensor([2, 0, 1])
    t_bar_nperm, _ = model.aggregate_sets(jf[:, perm_n], jm[:, perm_n], ef[:, perm_n], em[:, perm_n])
    torch.testing.assert_close(t_bar, t_bar_nperm, atol=1e-5, rtol=1e-5)


def test_aggregate_sets_fixed_shape_matches_per_event_reference():
    """Fixed-shape masked mean equals embedding each valid event separately and averaging, and
    non-finite padded slots (NaN/inf features) do not leak into T_bar."""
    torch.manual_seed(3)
    cfg = ModelConfig(embed_dim=8, jet_hidden_dim=16, jet_num_heads=2, jet_num_layers=1, event_hidden_dim=16, event_num_blocks=1)
    model = PairsModel(11, 16, torch.tensor([5.0, 2.5]), torch.tensor([2.9, 4.3]), cfg)
    model.eval()
    b, max_n, j = 5, 4, 6
    jf = torch.randn(b, max_n, j, 11)
    jm = torch.rand(b, max_n, j) < 0.6
    jm[..., 0] = True
    ef = torch.randn(b, max_n, 16)
    sizes = torch.tensor([4, 1, 2, 0, 3])
    em = torch.arange(max_n)[None, :] < sizes[:, None]
    with torch.no_grad():
        ref = torch.zeros(b, 8)
        for i in range(b):
            n = int(sizes[i])
            if n:
                ref[i] = model.embedder(jf[i, :n], jm[i, :n], ef[i, :n]).mean(dim=0)
        t_bar, counts = model.aggregate_sets(jf, jm, ef, em)
        assert torch.equal(counts, sizes)
        torch.testing.assert_close(t_bar, ref, atol=1e-5, rtol=1e-5)
        jf_bad, ef_bad = jf.clone(), ef.clone()
        jf_bad[~em] = float("nan")
        ef_bad[~em] = float("inf")
        t_bar_bad, _ = model.aggregate_sets(jf_bad, jm, ef_bad, em)
        assert torch.isfinite(t_bar_bad).all()
        torch.testing.assert_close(t_bar_bad, ref, atol=1e-5, rtol=1e-5)


def test_split_k_sampler_matches_dense_same_seed():
    """Split-K aggregate sampling consumes the same RNG as the dense product: identical N, N_hh and
    thetas, and T_bar equal up to fp32 summation order (pool sizes deliberately not multiples of S)."""
    from types import SimpleNamespace

    rng0 = np.random.default_rng(5)

    def pool(n, w):
        return SimpleNamespace(
            num_events=n,
            weights=np.full((n, 1), w) if w is not None else rng0.uniform(0.0, 0.05, size=(n, 3)),
        )

    split = SimpleNamespace(
        backgrounds=("top", "dy"),
        signal="HH",
        processes={"top": pool(1003, 0.1), "dy": pool(77, 0.5), "HH": pool(45, None)},
    )
    ps = ProcessSampler(split)
    prior = UniformPrior2D(PriorConfig(mu_min=0.0, mu_max=5.0, kl_min=-2.0, kl_max=4.0))
    emb = {n: rng0.normal(size=(split.processes[n].num_events, 6)).astype(np.float32) for n in split.processes}
    outs = []
    for split_k in (1, 32, 7):  # 1 = dense (single block)
        smp = VectorizedAggregateSampler.__new__(VectorizedAggregateSampler)
        smp.split_k = split_k
        VectorizedAggregateSampler.__init__(smp, ps, embeddings=emb, device=torch.device("cpu"))
        smp.max_chunk = 16
        torch.manual_seed(11)
        outs.append(smp.sample_batch(40, prior, np.random.default_rng(11), mc_bootstrap=True))
    for o in outs[1:]:
        assert torch.equal(o[0], outs[0][0])
        assert torch.equal(o[2], outs[0][2])
        assert torch.equal(o[3], outs[0][3])
        torch.testing.assert_close(o[1], outs[0][1], atol=1e-4, rtol=1e-4)
    assert int(outs[0][2].sum()) > 0


def _synthetic_small_set_split(n_hh=300, negative_events=(3, 41)):
    """Tiny split for Stage-1 sampler tests; a couple of HH events get a negative kl-interpolated weight."""
    from types import SimpleNamespace

    rng0 = np.random.default_rng(17)

    def pool(n, w):
        return SimpleNamespace(
            num_events=n,
            weights=w,
            jet_features=rng0.normal(size=(n, 4, 3)).astype(np.float32),
            jet_mask=rng0.uniform(size=(n, 4)) < 0.7,
            evt_features=rng0.normal(size=(n, 5)).astype(np.float32),
        )

    w_hh = rng0.uniform(0.001, 0.05, size=(n_hh, 3))
    for i in negative_events:
        w_hh[i] = (0.001, 0.05, 0.001)  # c_nom*w0 + c_kl0*w1 + c_kl2*w2 < 0 at some kl (e.g. kl ~ 3)
    top_w = np.concatenate([np.full(400, 0.1), rng0.uniform(0.01, 0.2, size=200)])[:, None]
    return SimpleNamespace(
        backgrounds=("top", "dy"),
        signal="HH",
        processes={"top": pool(600, top_w), "dy": pool(77, np.full((77, 1), 0.5)), "HH": pool(n_hh, w_hh)},
    )


@pytest.mark.parametrize("with_scores,is_mix", [(True, 0.5), (True, 0.8), (False, 0.5)])
def test_analytic_hh_sampler_matches_cdf_reference_same_seed(with_scores, is_mix):
    """The prefix-sum + binary-search HH sampler picks the same events / IS weights / RNG state as the dense CDF."""
    from pairs_bbtautau.physics import build_nuisance_model
    from pairs_bbtautau.config import NuisanceConfig

    split = _synthetic_small_set_split()
    rs = np.random.default_rng(3)
    scores = {n: rs.uniform(0.0, 1.0, p.num_events) for n, p in split.processes.items()} if with_scores else None
    nuis = build_nuisance_model(NuisanceConfig(mode="norm", log_sigmas={"top": 0.5, "dy": 0.5, "HH": 0.06}))
    ps = ProcessSampler(split, nuisance_model=nuis, hh_k_factor=3.0, event_scores=scores, is_mix=is_mix)
    assert len(ps._hh_neg) >= 2  # the negative-weight events are in the candidate set
    prior = UniformPrior2D(PriorConfig(mu_min=0.0, mu_max=150.0, kl_min=-5.0, kl_max=10.0))
    n_hh_slots = 0
    for seed in range(8):
        outs = []
        for analytic in (False, True):
            ps.hh_analytic = analytic
            rng = np.random.default_rng(seed)
            theta = prior.sample(128, rng)
            sizes = np.where(rng.uniform(size=128) < 0.9, 2, 1)
            psi = nuis.sample_prior(128, rng)
            out = ps.sample_small_sets_batch(theta, sizes, rng, psi=psi, return_is_weights=True)
            outs.append((out, rng.uniform()))
        (ref, nxt_ref), (new, nxt_new) = outs
        for a, b in zip(ref, new):
            assert torch.equal(a, b)
        assert float(ref[3].max()) <= (1.0 / (1.0 - is_mix)) ** 2 + 1e-6  # <= 1/(1-a) per event, N <= 2
        assert nxt_ref == nxt_new  # identical RNG consumption
        n_hh_slots += int((ref[0] != 0).any(dim=(2, 3)).sum())
    assert n_hh_slots > 100

    # direct comparison at extreme kl (where the negative events matter) and fallback outside the validated range
    ps.hh_analytic = True
    kls = np.concatenate([np.linspace(-20.0, 20.0, 41), np.full(20, 1.5), np.full(20, 3.0)])
    u = np.random.default_rng(1).uniform(size=len(kls))
    ev_a, iw_a = ps._hh_indices_analytic(kls, u)
    ev_r, iw_r = ps._hh_indices_reference(kls, u)
    assert np.array_equal(ev_a, ev_r)
    np.testing.assert_allclose(iw_a, iw_r, rtol=1e-12, atol=0.0)
    assert ps._hh_indices_analytic(np.array([25.0]), np.array([0.5])) is None


def test_vectorised_rate_multipliers_match_per_set_loop():
    from pairs_bbtautau.config import NuisanceConfig
    from pairs_bbtautau.physics import NuisanceModel, StatOnlyNuisanceModel, build_nuisance_model

    rng = np.random.default_rng(2)
    for cfg in (
        NuisanceConfig(mode="norm", log_sigmas={"top": 0.5, "HH": 0.06}),
        NuisanceConfig(mode="norm_shape", log_sigmas={"top": 0.5, "HH": 0.06}),
    ):
        nuis = build_nuisance_model(cfg)
        psi = nuis.sample_prior(37, rng)
        for proc in ("top", "HH", "not_a_process"):
            vec = nuis.rate_multipliers(proc, psi, 37)
            loop = np.array([nuis.process_rate_multiplier(proc, psi.slice(i)) for i in range(37)])
            assert vec.dtype == np.float64 and np.array_equal(vec, loop)
            assert np.array_equal(vec, NuisanceModel.rate_multipliers(nuis, proc, psi, 37))
    stat = StatOnlyNuisanceModel()
    assert np.array_equal(stat.rate_multipliers("top", stat.sample_prior(5, rng), 5), np.ones(5))


@pytest.mark.parametrize("mu_tilt_frac", [0.0, 0.5])
def test_end_to_end_pairs_smoke_pipeline(tmp_path: Path, mu_tilt_frac: float):
    # Synthetic miniature 2-process dataset to test Stage 1 -> Stage 2 -> Stage 3 -> Eval
    rng = np.random.default_rng(99)

    def _make_proc(name: str, n_ev: int, base_shift: float, w_cols: int, total_yield: float) -> ProcessData:
        raw_jets = rng.normal(loc=base_shift, scale=1.0, size=(n_ev, 6, 6)).astype(np.float32)
        raw_jets[:, :, 0:3] = 0.0
        raw_jets[:, 0:2, 0] = 1.0
        raw_jets[:, 2:4, 2] = 1.0
        jmask = np.zeros((n_ev, 6), dtype=bool)
        jmask[:, :4] = True
        invs = rng.normal(loc=base_shift, scale=0.5, size=(n_ev, 16)).astype(np.float32)
        weights = np.full((n_ev, w_cols), total_yield / n_ev, dtype=np.float64)
        if w_cols == 3:
            weights[:, 1] *= 1.5
            weights[:, 2] *= 0.7
        return ProcessData(
            name=name,
            raw_jets=raw_jets,
            jet_mask=jmask,
            evt_invariants=invs,
            weights=weights,
            n_gen=n_ev,
            n_csv_events=n_ev,
        )

    procs = {
        "top": _make_proc("top", 200, 0.0, 1, 80.0),
        "HH": _make_proc("HH", 200, 2.0, 3, 10.0),
    }

    cfg = PairsConfig(
        prior=PriorConfig(mu_min=0.0, mu_max=5.0, kl_min=-2.0, kl_max=4.0),
        data=DataConfig(
            data_dir=tmp_path,
            cache_dir=tmp_path / "cache",
            max_jets=6,
            backgrounds=("top",),
            signal="HH",
        ),
        model=ModelConfig(
            embed_dim=16,
            jet_hidden_dim=16,
            jet_num_heads=2,
            jet_num_layers=1,
            event_hidden_dim=32,
            event_num_blocks=1,
            flow_num_transforms=2,
            flow_hidden_dim=32,
            flow_num_blocks=1,
            flow_num_bins=6,
            context_hidden_dim=32,
        ),
        train=TrainConfig(
            seed=7,
            device="cpu",
            stage1_epochs=2,
            stage1_batches_per_epoch=5,
            stage1_batch_size=32,
            stage1_val_sets=64,
            stage2_embed_batch_size=64,
            stage2_n_train_sets=120,
            stage2_n_val_sets=40,
            stage2_n_test_sets=40,
            stage3_epochs=3,
            stage3_batch_size=32,
            stage3_mu_tilt_frac=mu_tilt_frac,
            eval_num_samples=50,
            eval_acauc_levels=25,
        ),
        output_dir=tmp_path / "out",
    )

    splits, stats = build_splits(procs, cfg.data)
    prior = UniformPrior2D(cfg.prior)
    device = torch.device("cpu")
    model = PairsModel(
        jet_feat_dim=stats.jet_dim,
        evt_feat_dim=stats.evt_dim,
        theta_mean=torch.tensor(prior.mean, dtype=torch.float32),
        theta_std=torch.tensor(prior.std, dtype=torch.float32),
        cfg=cfg.model,
    )

    h1 = train_stage1(model, splits["train_s1"], splits["val"], prior, stats, cfg, device)
    assert len(h1["val_nll"]) == 2 and np.isfinite(h1["val_nll"]).all()

    aggs = run_stage2(model, splits, prior, cfg, device)
    assert aggs["train"]["T_bar"].shape == (120, 16)
    assert aggs["test"]["T_bar"].shape == (40, 16)

    h3 = train_stage3(model, aggs["train"], aggs["val"], prior, stats, cfg, device)
    assert len(h3["val_nll"]) == 3 and np.isfinite(h3["val_nll"]).all()
    assert model.is_mu_tilted == (mu_tilt_frac > 0.0)

    res = evaluate_stage3_model(
        model, prior, aggs["test"], device=device, num_samples=50, num_acauc_levels=25
    )
    assert np.isfinite(res.test_nll)
    assert 0.0 <= res.acauc_2d_hpd <= 0.5
    assert 0.0 <= res.acauc_mu_marginal <= 0.5
    assert 0.0 <= res.acauc_kl_marginal <= 0.5
    assert res.rmae_mu >= 0.0 and res.rmae_kl >= 0.0


def test_benchmarks_rate_binned_and_nre_oracle() -> None:
    """Verify Rate-only, Binned 2D, and N=1 NRE Oracle on synthetic splits."""
    from pairs_bbtautau.benchmarks import (
        BinnedLikelihoodModel,
        evaluate_nre_oracle_sets,
        evaluate_rate_only_baseline,
        sample_full_test_sets,
        train_nre_oracle,
    )

    rng = np.random.default_rng(99)

    def _make_proc(name: str, n_ev: int, base_shift: float, w_cols: int, total_yield: float) -> ProcessData:
        raw_jets = np.zeros((n_ev, 6, 6), dtype=np.float32)
        raw_jets[:, :4, 3:6] = rng.normal(loc=base_shift * 20.0, scale=30.0, size=(n_ev, 4, 3)).astype(np.float32)
        raw_jets[:, :2, 0] = 1.0
        raw_jets[:, 2:4, 2] = 1.0
        jmask = np.zeros((n_ev, 6), dtype=bool)
        jmask[:, :4] = True
        invs = rng.normal(loc=1.0 + base_shift * 0.2, scale=0.2, size=(n_ev, 16)).astype(np.float32)
        weights = np.full((n_ev, w_cols), total_yield / n_ev, dtype=np.float64)
        if w_cols == 3:
            weights[:, 1] *= 1.5
            weights[:, 2] *= 0.7
        return ProcessData(
            name=name,
            raw_jets=raw_jets,
            jet_mask=jmask,
            evt_invariants=invs,
            weights=weights,
            n_gen=n_ev,
            n_csv_events=n_ev,
        )

    procs = {
        "top": _make_proc("top", 120, 0.0, 1, 40.0),
        "HH": _make_proc("HH", 120, 1.0, 3, 5.0),
    }
    data_cfg = DataConfig(
        backgrounds=("top",),
        signal="HH",
        lumi_pb_inv=1.0,
        max_jets=6,
    )
    splits, stats = build_splits(procs, data_cfg)
    prior = UniformPrior2D(PriorConfig(mu_min=0.0, mu_max=5.0, kl_min=-2.0, kl_max=5.0))
    rng = np.random.default_rng(99)
    train_sampler = ProcessSampler(splits["train_s3"])
    test_sampler = ProcessSampler(splits["test"])

    datasets = sample_full_test_sets(test_sampler, prior, stats, n_sets=8, rng=rng)
    assert datasets.theta.shape == (8, 2)
    assert len(datasets.m_bbtt) == 8

    rate_res, rate_post, _, _ = evaluate_rate_only_baseline(
        test_sampler, prior, datasets.theta, datasets.n_events, n_mu=11, n_kl=13, num_samples=50, num_acauc_levels=11, rng=rng
    )
    assert np.isfinite(rate_res.test_nll) and rate_post.shape == (8, 11, 13)

    binned = BinnedLikelihoodModel(train_sampler, stats)
    bin_res, bin_post, _, _ = binned.evaluate(
        datasets, prior, n_mu=11, n_kl=13, num_samples=50, num_acauc_levels=11, rng=rng
    )
    assert np.isfinite(bin_res.test_nll) and bin_post.shape == (8, 11, 13)

    mcfg = ModelConfig(embed_dim=8, jet_hidden_dim=16, jet_num_heads=2, jet_num_layers=1, event_hidden_dim=16, event_num_blocks=1)
    oracle = train_nre_oracle(
        splits["train_s1"], splits["val"], prior, stats, mcfg, torch.device("cpu"),
        epochs=1, batches_per_epoch=2, batch_size=16, mu_max_train=10.0,
    )
    nre_res, nre_post, _, _ = evaluate_nre_oracle_sets(
        oracle, test_sampler, datasets, prior, torch.device("cpu"),
        n_mu=11, n_kl=13, num_samples=50, num_acauc_levels=11, rng=rng,
    )
    assert np.isfinite(nre_res.test_nll) and nre_post.shape == (8, 11, 13)


def test_stage1_importance_weighted_and_m_max(tmp_path: Path) -> None:
    """Verify importance-weighted Stage 1 unbiasedness and Corollary 3 M>2 training."""
    rng = np.random.default_rng(77)

    def _make_proc(name: str, n_ev: int, w_cols: int, total_yield: float) -> ProcessData:
        raw_jets = np.zeros((n_ev, 6, 6), dtype=np.float32)
        raw_jets[:, :4, 3:6] = rng.normal(0.0, 20.0, size=(n_ev, 4, 3)).astype(np.float32)
        raw_jets[:, :2, 0] = 1.0
        raw_jets[:, 2:4, 2] = 1.0
        jmask = np.zeros((n_ev, 6), dtype=bool)
        jmask[:, :4] = True
        invs = rng.normal(0.0, 1.0, size=(n_ev, 16)).astype(np.float32)
        weights = np.full((n_ev, w_cols), total_yield / n_ev, dtype=np.float64)
        if w_cols == 3:
            weights[:, 1] *= 1.4
            weights[:, 2] *= 0.8
        return ProcessData(
            name=name,
            raw_jets=raw_jets,
            jet_mask=jmask,
            evt_invariants=invs,
            weights=weights,
            n_gen=n_ev,
            n_csv_events=n_ev,
        )

    procs = {"top": _make_proc("top", 100, 1, 50.0), "HH": _make_proc("HH", 100, 3, 10.0)}
    data_cfg = DataConfig(backgrounds=("top",), signal="HH", lumi_pb_inv=1.0, max_jets=6)
    splits, stats = build_splits(procs, data_cfg)
    prior = UniformPrior2D(PriorConfig(mu_min=0.0, mu_max=5.0, kl_min=-2.0, kl_max=4.0))

    sampler = ProcessSampler(splits["train_s1"])
    thetas = prior.sample(4096, rng)
    sizes = np.where(rng.integers(0, 2, size=4096) == 0, 1, 4)
    _, _, _, iw = sampler.sample_small_sets_importance_weighted(thetas, sizes, rng)
    assert iw.shape == (4096,)
    assert abs(float(iw.mean()) - 1.0) < 0.1

    cfg = PairsConfig(
        prior=prior.cfg,
        data=data_cfg,
        model=ModelConfig(
            embed_dim=8, jet_hidden_dim=16, jet_num_heads=2, jet_num_layers=1,
            event_hidden_dim=16, event_num_blocks=1, flow_num_transforms=2,
            flow_hidden_dim=16, flow_num_blocks=1, flow_num_bins=6, context_hidden_dim=16,
        ),
        train=TrainConfig(
            seed=11, device="cpu", stage1_epochs=2, stage1_batches_per_epoch=3,
            stage1_batch_size=16, stage1_val_sets=32, stage1_m_max=4,
            stage1_importance_weighted=True,
        ),
        output_dir=tmp_path / "iw_out",
    )
    model = PairsModel(
        stats.jet_dim, stats.evt_dim, torch.tensor(prior.mean, dtype=torch.float32), torch.tensor(prior.std, dtype=torch.float32), cfg.model
    )
    hist = train_stage1(model, splits["train_s1"], splits["val"], prior, stats, cfg, torch.device("cpu"))
    assert len(hist["val_nll"]) == 2 and np.isfinite(hist["val_nll"]).all()


def test_mc_bootstrap_exact_variance() -> None:
    """Verify Poisson MC-weight bootstrap reproduces Var(N) = Lambda + sum w_i^2."""
    rng = np.random.default_rng(123)
    n_mc = 50
    w_val = 2.0  # Lambda = 100, sum w_i^2 = 50 * 4 = 200 -> Var(N) = 300
    raw_jets = np.zeros((n_mc, 6, 6), dtype=np.float32)
    jmask = np.ones((n_mc, 6), dtype=bool)
    invs = np.zeros((n_mc, 16), dtype=np.float32)
    procs = {
        "top": ProcessData("top", raw_jets, jmask, invs, np.full((n_mc, 1), w_val), n_mc, n_mc),
        "HH": ProcessData("HH", raw_jets, jmask, invs, np.zeros((n_mc, 3)), n_mc, n_mc),
    }
    data_cfg = DataConfig(
        backgrounds=("top",), signal="HH", lumi_pb_inv=1.0, max_jets=6,
        stage1_train_frac=0.25, stage3_train_frac=0.25, val_frac=0.25, test_frac=0.25,
    )
    splits, _ = build_splits(procs, data_cfg)
    # Use test split where compensated w_val = 2.0 * 4 = 8.0, n_split = 12 or 13 -> check exact formula
    pool = splits["train_s3"].processes["top"]
    w_arr = pool.weights[:, 0]
    lam = float(w_arr.sum())
    expected_var = lam + float(np.sum(w_arr ** 2))

    sampler = ProcessSampler(splits["train_s3"])
    prior = UniformPrior2D(PriorConfig(mu_min=0.0, mu_max=1.0, kl_min=0.0, kl_max=2.0))
    embs = {
        "top": rng.normal(size=(pool.num_events, 4)).astype(np.float32),
        "HH": np.zeros((splits["train_s3"].processes["HH"].num_events, 4), dtype=np.float32),
    }
    fixed = np.zeros((4000, 2), dtype=np.float32)
    agg = sampler.sample_aggregated_datasets(embs, prior, n_datasets=4000, rng=rng, fixed_thetas=fixed, mc_bootstrap=True)
    emp_mean = float(agg["N"].mean())
    emp_var = float(agg["N"].var())
    assert abs(emp_mean - lam) / lam < 0.05
    assert abs(emp_var - expected_var) / expected_var < 0.12


def test_lognormal_nuisance_model_and_sampling() -> None:
    """Verify LogNormalNormNuisanceModel increases dataset count variance as expected."""
    from pairs_bbtautau.config import NuisanceConfig
    from pairs_bbtautau.physics import build_nuisance_model

    rng = np.random.default_rng(321)
    n_mc = 40
    raw_jets = np.zeros((n_mc, 6, 6), dtype=np.float32)
    jmask = np.ones((n_mc, 6), dtype=bool)
    invs = np.zeros((n_mc, 16), dtype=np.float32)
    procs = {
        "top": ProcessData("top", raw_jets, jmask, invs, np.full((n_mc, 1), 25.0), n_mc, n_mc),
        "HH": ProcessData("HH", raw_jets, jmask, invs, np.full((n_mc, 3), 0.5), n_mc, n_mc),
    }
    splits, _ = build_splits(procs, DataConfig(backgrounds=("top",), signal="HH", lumi_pb_inv=1.0, max_jets=6))
    nuis = build_nuisance_model(NuisanceConfig(mode="norm", log_sigmas={"top": 0.50, "HH": 0.06}))
    sampler = ProcessSampler(splits["train_s3"], nuisance_model=nuis)
    prior = UniformPrior2D(PriorConfig(mu_min=0.0, mu_max=2.0, kl_min=0.0, kl_max=2.0))

    # Check IW Stage 1 sampling with nuisances
    thetas = prior.sample(64, rng)
    sizes = np.full(64, 2, dtype=np.int64)
    psi_s1 = nuis.sample_prior(64, rng)
    _, _, _, iw = sampler.sample_small_sets_importance_weighted(thetas, sizes, rng, psi=psi_s1)
    assert iw.shape == (64,) and torch.isfinite(iw).all()

    # Check Stage 2 aggregated counts reflect log-normal variance
    embs = {
        "top": np.zeros((splits["train_s3"].processes["top"].num_events, 4), dtype=np.float32),
        "HH": np.zeros((splits["train_s3"].processes["HH"].num_events, 4), dtype=np.float32),
    }
    agg = sampler.sample_aggregated_datasets(
        embs, prior, n_datasets=1000, rng=rng, fixed_thetas=np.zeros((1000, 2), dtype=np.float32)
    )
    # With sigma_top=0.50 and Lambda_top=1000, std(N) >> sqrt(1000) ~ 31.6
    assert float(agg["N"].std()) > 300.0


def test_shape_nuisance_jes_tes_pipeline(tmp_path: Path) -> None:
    """Verify CombinedNormAndShapeNuisanceModel (JES/TES/JER) end-to-end through Stages 1-2."""
    from pairs_bbtautau.config import NuisanceConfig
    from pairs_bbtautau.physics import build_nuisance_model

    rng = np.random.default_rng(456)

    def _make_valid_proc(name: str, n_ev: int, w_cols: int, total_yield: float) -> ProcessData:
        raw_jets = np.zeros((n_ev, 6, 6), dtype=np.float32)
        raw_jets[:, :2, 0] = 1.0  # 2 b-jets
        raw_jets[:, 2:4, 2] = 1.0  # 2 taus
        # Back-to-back-ish jets giving m_bb ~ 120, m_tt ~ 90, m_bbtt > 200
        raw_jets[:, 0, 3:6] = [60.0, 10.0, 20.0]
        raw_jets[:, 1, 3:6] = [-60.0, -10.0, -20.0]
        raw_jets[:, 2, 3:6] = [10.0, 45.0, 15.0]
        raw_jets[:, 3, 3:6] = [-10.0, -45.0, -15.0]
        raw_jets[:, :4, 3:6] += rng.normal(0.0, 3.0, size=(n_ev, 4, 3)).astype(np.float32)
        jmask = np.zeros((n_ev, 6), dtype=bool)
        jmask[:, :4] = True
        invs = rng.normal(0.0, 1.0, size=(n_ev, 16)).astype(np.float32)
        weights = np.full((n_ev, w_cols), total_yield / n_ev, dtype=np.float64)
        return ProcessData(name, raw_jets, jmask, invs, weights, n_ev, n_ev)

    procs = {"top": _make_valid_proc("top", 80, 1, 50.0), "HH": _make_valid_proc("HH", 80, 3, 10.0)}
    data_cfg = DataConfig(backgrounds=("top",), signal="HH", lumi_pb_inv=1.0, max_jets=6)
    splits, stats = build_splits(procs, data_cfg)
    nuis = build_nuisance_model(
        NuisanceConfig(mode="norm_shape", log_sigmas={"top": 0.2, "HH": 0.06}, jes_sigma=0.03, tes_sigma=0.03, jer_sigma=0.05)
    )
    cfg = PairsConfig(
        prior=PriorConfig(mu_min=0.0, mu_max=5.0, kl_min=-2.0, kl_max=4.0),
        data=data_cfg,
        model=ModelConfig(
            embed_dim=8, jet_hidden_dim=16, jet_num_heads=2, jet_num_layers=1,
            event_hidden_dim=16, event_num_blocks=1, flow_num_transforms=2,
            flow_hidden_dim=16, flow_num_blocks=1, flow_num_bins=6, context_hidden_dim=16,
        ),
        train=TrainConfig(
            seed=19, device="cpu", stage1_epochs=1, stage1_batches_per_epoch=2,
            stage1_batch_size=16, stage1_val_sets=16,
            stage2_n_train_sets=32, stage2_n_val_sets=16, stage2_n_test_sets=16,
        ),
        nuisance=NuisanceConfig(mode="norm_shape"),
        output_dir=tmp_path / "shape_out",
    )
    prior = UniformPrior2D(cfg.prior)
    model = PairsModel(stats.jet_dim, stats.evt_dim, torch.tensor(prior.mean, dtype=torch.float32), torch.tensor(prior.std, dtype=torch.float32), cfg.model)
    h1 = train_stage1(model, splits["train_s1"], splits["val"], prior, stats, cfg, torch.device("cpu"), nuisance_model=nuis)
    assert np.isfinite(h1["val_nll"]).all()
    aggs = run_stage2(model, splits, prior, cfg, torch.device("cpu"), nuisance_model=nuis, feature_stats=stats)
    assert aggs["train"]["T_bar"].shape == (32, 8) and np.isfinite(aggs["train"]["T_bar"]).all()


def test_stage1_custom_importance_sampler_unbiased(tmp_path) -> None:
    """Verify user-pluggable EventImportanceSampler and NominalClassifierImportanceSampler."""
    from pairs_bbtautau.physics import EventImportanceSampler

    rng = np.random.default_rng(101)
    n_mc = 120
    raw_jets = np.zeros((n_mc, 6, 6), dtype=np.float32)
    raw_jets[:, :4, 3:6] = rng.normal(0.0, 30.0, size=(n_mc, 4, 3)).astype(np.float32)
    raw_jets[:, :2, 0] = 1.0
    raw_jets[:, 2:4, 2] = 1.0
    jmask = np.zeros((n_mc, 6), dtype=bool)
    jmask[:, :4] = True
    invs = rng.normal(0.0, 1.0, size=(n_mc, 16)).astype(np.float32)
    procs = {
        "top": ProcessData("top", raw_jets, jmask, invs, np.ones((n_mc, 1)), n_mc, n_mc),
        "HH": ProcessData("HH", raw_jets, jmask, invs, np.ones((n_mc, 3)), n_mc, n_mc),
    }
    dcfg = DataConfig(backgrounds=("top",), signal="HH", lumi_pb_inv=1.0, max_jets=6)
    splits, fstats = build_splits(procs, dcfg)
    prior = UniformPrior2D(PriorConfig(mu_min=0.0, mu_max=5.0, kl_min=-2.0, kl_max=4.0))

    class TailSampler:
        def score_split(self, split) -> dict[str, np.ndarray]:
            return {
                p: np.where(pool.evt_features[:, 0] > 0.5, 10.0, 0.1).astype(np.float64)
                for p, pool in split.processes.items()
            }

    custom = TailSampler()
    assert isinstance(custom, EventImportanceSampler)
    scores = custom.score_split(splits["train_s1"])

    smp_nom = ProcessSampler(splits["train_s1"], hh_k_factor=1.0)
    smp_is = ProcessSampler(splits["train_s1"], hh_k_factor=1.0, event_scores=scores)
    n_sets = 4000
    theta = prior.sample(n_sets, rng)
    sizes = rng.integers(1, 3, size=n_sets)
    _, _, ef_nom = smp_nom.sample_small_sets_batch(theta, sizes, rng)
    _, _, ef_is, iw = smp_is.sample_small_sets_batch(theta, sizes, rng, return_is_weights=True)

    iw_np = iw.numpy()
    assert iw_np.shape == (n_sets,) and np.all((iw_np > 0.0) & (iw_np <= 4.0001))
    assert np.isclose(iw_np.mean(), 1.0, atol=0.04)
    # High-score tail is oversampled under proposal q compared to nominal p
    assert float((ef_is[:, 0, 0] > 0.5).float().mean()) > float((ef_nom[:, 0, 0] > 0.5).float().mean()) + 0.08
    # Unweighted estimator matches nominal expectation
    mean_nom = float(ef_nom[:, 0, 0].mean())
    mean_is = float((ef_is[:, 0, 0] * iw).mean())
    assert abs(mean_is - mean_nom) < 0.08

    mcfg = ModelConfig(
        embed_dim=8, jet_hidden_dim=16, jet_num_heads=2, jet_num_layers=1,
        event_hidden_dim=16, event_num_blocks=1, flow_num_transforms=2,
        flow_hidden_dim=16, flow_num_blocks=1, flow_num_bins=6, context_hidden_dim=16,
    )
    tcfg = TrainConfig(
        device="cpu",
        stage1_epochs=2,
        stage1_batches_per_epoch=3,
        stage1_batch_size=16,
        stage1_val_sets=32,
        stage1_importance_weighted=False,
    )
    cfg = PairsConfig(data=dcfg, prior=prior.cfg, model=mcfg, train=tcfg, output_dir=tmp_path)
    model = PairsModel(
        fstats.jet_dim, fstats.evt_dim, torch.tensor(prior.mean, dtype=torch.float32), torch.tensor(prior.std, dtype=torch.float32), mcfg
    )
    hist = train_stage1(
        model, splits["train_s1"], splits["val"], prior, fstats, cfg, torch.device("cpu"), importance_sampler=custom
    )
    assert len(hist["val_nll"]) == 2 and all(np.isfinite(hist["val_nll"]))
    assert (tmp_path / "checkpoints" / "stage1_last.pt").exists()

    # Built-in NominalClassifierImportanceSampler via stage1_clf_is=True and stage1_n2_frac=0.8
    cfg.train.stage1_clf_is = True
    cfg.train.stage1_n2_frac = 0.8
    hist_clf = train_stage1(model, splits["train_s1"], splits["val"], prior, fstats, cfg, torch.device("cpu"))
    assert len(hist_clf["val_nll"]) == 2 and all(np.isfinite(hist_clf["val_nll"]))

    # Reference-ensemble IS (saved ensemble path), p_s/p_b and posterior scores, configurable mix
    from pairs_bbtautau.reference_ratio import (
        Calibration, MulticlassRatioNet, RatioEstimator, ReferenceRatioEnsemble, ReferenceRatioImportanceSampler,
    )

    classes = ("HH_kl1", "HH_kl0", "HH_kl2", "top")
    torch.manual_seed(0)
    nets = [MulticlassRatioNet(fstats.jet_dim, fstats.evt_dim, mcfg, len(classes)).eval() for _ in range(2)]
    est = RatioEstimator(classes, np.array([1.0, 1.2, 0.8]), {"top": 50.0}, kl_prior=(-2.0, 4.0), log_sigmas={"top": 0.5})
    ens = ReferenceRatioEnsemble(mcfg, fstats.jet_dim, fstats.evt_dim, est, nets, Calibration.identity(len(classes)), stats=fstats)
    ens.save(tmp_path / "ref.pt")
    tr = splits["train_s1"]
    ris = ReferenceRatioImportanceSampler.load(tmp_path / "ref.pt", "cpu")
    lr, sc = ris.log_ratio_split(tr), ris.score_split(tr)
    post = ReferenceRatioImportanceSampler(ens, "cpu", score="posterior").score_split(tr)
    wb = {p: np.abs(tr.processes[p].weights).max(axis=1) for p in tr.backgrounds}
    for v in (sc, post):  # one global scale: |w|-weighted mean 1 over all background events
        assert np.isclose(sum(wb[p] @ v[p] for p in wb) / sum(w.sum() for w in wb.values()), 1.0)
    scale = [float(np.median(sc[p] / np.exp(lr[p]))) for p in tr.processes]
    for p, pool in tr.processes.items():
        for v in (sc[p], post[p]):
            assert np.all(v >= 0.0)
            assert np.all(np.diff(v[np.argsort(lr[p])]) >= -1e-9)  # monotone in ln p_s/p_b
        np.testing.assert_allclose(sc[p], scale[0] * np.exp(lr[p]), rtol=1e-6)  # same constant for every pool
    np.testing.assert_allclose(scale, scale[0], rtol=1e-6)
    with pytest.raises(ValueError):
        ReferenceRatioImportanceSampler(ens, "cpu", score="logit")
    cfg.train.stage1_reference_is = str(tmp_path / "ref.pt")
    with pytest.raises(ValueError, match="mutually exclusive"):
        train_stage1(model, splits["train_s1"], splits["val"], prior, fstats, cfg, torch.device("cpu"))
    cfg.train.stage1_clf_is = False
    cfg.train.stage1_is_mix = 0.8
    hist_ref = train_stage1(model, splits["train_s1"], splits["val"], prior, fstats, cfg, torch.device("cpu"))
    assert len(hist_ref["val_nll"]) == 2 and all(np.isfinite(hist_ref["val_nll"]))
    cfg.train.stage1_is_mode, cfg.train.stage1_is_mix = "split", 2.0 / 3.0
    hist_split = train_stage1(model, splits["train_s1"], splits["val"], prior, fstats, cfg, torch.device("cpu"))
    assert len(hist_split["val_nll"]) == 2 and all(np.isfinite(hist_split["val_nll"]))
    cfg.train.stage1_is_mode = "thin"
    hist_thin = train_stage1(model, splits["train_s1"], splits["val"], prior, fstats, cfg, torch.device("cpu"))
    assert len(hist_thin["val_nll"]) == 2 and all(np.isfinite(hist_thin["val_nll"]))
    cfg.train.stage1_is_score = "posterior"
    with pytest.raises(ValueError, match="ratio"):
        train_stage1(model, splits["train_s1"], splits["val"], prior, fstats, cfg, torch.device("cpu"))
    cfg.train.stage1_is_score = "ratio"
    cfg.train.stage1_is_mode, cfg.train.stage1_is_mix = "within", 0.8
    with pytest.raises(ValueError):
        ProcessSampler(splits["train_s1"], event_scores=sc, is_mix=1.0)


@pytest.mark.parametrize("is_mix", [0.5, 2.0 / 3.0])
def test_split_mode_sampler_unbiased(is_mix):
    """is_mode='split': (1-a) nominal + a/2 untilted HH + a/2 globally tilted background; weighted means match p."""
    from pairs_bbtautau.physics import hh_reweight_coefficients

    split = _synthetic_small_set_split()
    for k, p in enumerate(("top", "dy", "HH")):
        split.processes[p].evt_features[:, 4] = k  # process tag
    rs = np.random.default_rng(5)
    scores = {b: np.exp(2.0 * split.processes[b].evt_features[:, 0].astype(np.float64)) for b in split.backgrounds}
    scores["dy"] *= 3.0  # cross-pool scale matters in split mode
    ps = ProcessSampler(split, hh_k_factor=3.0, event_scores=scores, is_mix=is_mix, is_mode="split")
    nom = ProcessSampler(split, hh_k_factor=3.0)
    assert ps.hh_scores is None and not ps.bkg_prop_cdfs  # HH untilted, no within-process tilt

    n = 200_000
    theta = np.tile([[0.02, 2.0]], (n, 1))
    sizes = np.ones(n, dtype=np.int64)
    _, _, ef, iw = ps.sample_small_sets_batch(theta, sizes, rs, return_is_weights=True)
    ef, iw = ef[:, 0].numpy().astype(np.float64), iw.numpy().astype(np.float64)
    assert iw.max() <= 1.0 / (1.0 - is_mix) + 1e-6

    # exact expectations under p at theta
    y = {b: nom.bkg_yields[b] for b in split.backgrounds}
    y["HH"] = float(nom.hh_expected_yield(0.02, 2.0))
    tot = sum(y.values())
    c = np.array(hh_reweight_coefficients(2.0))
    exp_f, exp_tag = 0.0, {}
    for k, p in enumerate(("top", "dy", "HH")):
        pool = split.processes[p]
        w = np.maximum(pool.weights @ c if p == "HH" else pool.weights[:, 0], 0.0)
        pi = y[p] / tot
        exp_f += pi * float(w @ pool.evt_features[:, 0]) / w.sum()
        exp_tag[k] = pi
    is_hh = ef[:, 4] == 2
    assert abs(is_hh.mean() - (0.5 * is_mix + (1 - is_mix) * exp_tag[2])) < 0.01  # HH oversampled as designed
    assert is_hh.mean() > 10 * exp_tag[2]
    for k in range(3):
        assert abs(np.mean(iw * (ef[:, 4] == k)) - exp_tag[k]) < 0.01
    assert abs(np.mean(iw * ef[:, 0]) - exp_f) < 0.02
    assert abs(iw.mean() - 1.0) < 0.01
    summ = ps.proposal_summary()
    assert set(summ) == {"top", "dy", "HH"} and abs(summ["top"]["tilt_share"] + summ["dy"]["tilt_share"] - 1.0) < 1e-9
    with pytest.raises(ValueError, match="is_mode"):
        ProcessSampler(split, event_scores=scores, is_mode="global")
    with pytest.raises(ValueError, match="every background"):
        ProcessSampler(split, event_scores={"top": scores["top"]}, is_mode="split")


def test_thin_mode_sampler_draws_thinned_model():
    """is_mode='thin': unweighted draws from lambda(x|theta) pi(x); process shares Y_p <pi>_p, events w pi."""
    from pairs_bbtautau.physics import hh_reweight_coefficients, thin_keep_probability

    split = _synthetic_small_set_split()
    for k, p in enumerate(("top", "dy", "HH")):
        split.processes[p].evt_features[:, 4] = k  # process tag
    scores = {p: np.exp(1.5 * split.processes[p].evt_features[:, 0].astype(np.float64)) for p in ("top", "dy", "HH")}
    scores["HH"] *= 5.0  # signal more signal-like than the backgrounds
    ps = ProcessSampler(split, hh_k_factor=3.0, event_scores=scores, is_mode="thin", thin_mu0=2.0)
    nom = ProcessSampler(split, hh_k_factor=3.0)
    b_tot = sum(nom.bkg_yields.values())
    s_sm = float(split.processes["HH"].weights[:, 0].sum()) * 3.0
    assert np.isclose(ps.thin_r_sat, b_tot / (2.0 * s_sm))
    pi = {p: thin_keep_probability(scores[p], ps.thin_r_sat) for p in scores}
    assert np.all(pi["top"] >= 1.0) and np.all(pi["top"] <= 1.0 + ps.thin_r_sat)

    rs = np.random.default_rng(9)
    n = 200_000
    theta = np.tile([[0.5, 2.0]], (n, 1))
    _, _, ef, iw = ps.sample_small_sets_batch(theta, np.ones(n, dtype=np.int64), rs, return_is_weights=True)
    ef = ef[:, 0].numpy().astype(np.float64)
    assert np.all(iw.numpy() == 1.0)

    c = np.array(hh_reweight_coefficients(2.0))
    y, wp, exp_f = {}, {}, {}
    for p in ("top", "dy", "HH"):
        pool = split.processes[p]
        w = np.maximum(pool.weights @ c if p == "HH" else pool.weights[:, 0], 0.0)
        wp[p] = w * pi[p]
        exp_f[p] = float(wp[p] @ pool.evt_features[:, 0]) / wp[p].sum()
        y[p] = nom.bkg_yields[p] if p != "HH" else float(nom.hh_expected_yield(0.5, 2.0))
        y[p] *= wp[p].sum() / w.sum()  # Y_p <pi>_p
    tot = sum(y.values())
    for k, p in enumerate(("top", "dy", "HH")):
        sel = ef[:, 4] == k
        assert abs(sel.mean() - y[p] / tot) < 0.006
        assert abs(ef[sel, 0].mean() - exp_f[p]) < 0.03
    summ = ps.proposal_summary()
    assert abs(sum(r["slot_share"] for r in summ.values()) - 1.0) < 1e-9
    assert summ["HH"]["slot_share"] > summ["HH"]["slot_share_true"]  # signal enriched
    with pytest.raises(ValueError, match="every process"):
        ProcessSampler(split, event_scores={"top": scores["top"]}, is_mode="thin")
    with pytest.raises(ValueError, match="thin_mu0"):
        ProcessSampler(split, event_scores=scores, is_mode="thin", thin_mu0=0.0)


def test_binned_nominal_classifier_non_nominal_nuisance() -> None:
    from pairs_bbtautau.benchmarks import (
        BinnedClassifierNuisanceModel,
        make_theta_grid,
        train_nominal_classifier,
    )
    from pairs_bbtautau.config import NuisanceConfig
    from pairs_bbtautau.data import featurize_raw_jets
    from pairs_bbtautau.physics import apply_shape_nuisance_to_raw_jets, build_nuisance_model

    rng = np.random.default_rng(321)
    n_mc = 80
    raw_jets = np.zeros((n_mc, 6, 6), dtype=np.float32)
    raw_jets[:, :4, 3:6] = rng.normal(0.0, 30.0, size=(n_mc, 4, 3)).astype(np.float32)
    raw_jets[:, :2, 0] = 1.0
    raw_jets[:, 2:4, 2] = 1.0
    jmask = np.zeros((n_mc, 6), dtype=bool)
    jmask[:, :4] = True
    invs = rng.normal(0.0, 1.0, size=(n_mc, 16)).astype(np.float32)
    procs = {
        "top": ProcessData("top", raw_jets, jmask, invs, np.ones((n_mc, 1)), n_mc, n_mc),
        "HH": ProcessData("HH", raw_jets, jmask, invs, np.ones((n_mc, 3)), n_mc, n_mc),
    }
    dcfg = DataConfig(backgrounds=("top",), signal="HH", lumi_pb_inv=1.0, max_jets=6)
    splits, fstats = build_splits(procs, dcfg)
    prior = UniformPrior2D(PriorConfig(mu_min=0.0, mu_max=5.0, kl_min=-2.0, kl_max=4.0))
    mcfg = ModelConfig(embed_dim=8, jet_hidden_dim=16, jet_num_heads=2, jet_num_layers=1, event_hidden_dim=16, event_num_blocks=1)
    dev = torch.device("cpu")

    clf = train_nominal_classifier(
        splits["train_s1"], splits["val"], mcfg, dev, epochs=2, batches_per_epoch=2, batch_size=16
    )
    ncfg = NuisanceConfig(mode="norm_shape")
    nuis = build_nuisance_model(ncfg)
    tmpl_sampler = ProcessSampler(splits["train_s3"], nuis, feature_stats=fstats)
    binned = BinnedClassifierNuisanceModel(
        clf, tmpl_sampler, fstats, nuis, dev, n_bins=6, n_nuis_samples=8
    )

    # Generate an observed histogram at a non-nominal nuisance point (JES=+3%, TES=-3%, top norm=1.3x)
    test_pool = splits["test"].processes["top"]
    shifted = apply_shape_nuisance_to_raw_jets(test_pool.raw_jets, test_pool.jet_mask, 1.03, 0.97, 0.05, rng=rng)
    jf, ef, _ = featurize_raw_jets(shifted, test_pool.jet_mask, fstats)
    sc = binned.transform_scores(clf.score_arrays(jf, test_pool.jet_mask, ef, device=dev))
    obs_hist = np.histogram(sc, bins=binned.bin_edges, weights=test_pool.weights[:, 0] * 1.3)[0][None, :]

    mu_grid, kl_grid, _ = make_theta_grid(prior, n_mu=11, n_kl=13)
    ll_nb = binned.log_likelihood_grid(obs_hist, mu_grid, kl_grid, include_mc_stat=True)
    ll_pois = binned.log_likelihood_grid(obs_hist, mu_grid, kl_grid, include_mc_stat=False)
    assert ll_nb.shape == (1, 11, 13) and np.all(np.isfinite(ll_nb))
    assert ll_pois.shape == (1, 11, 13) and np.all(np.isfinite(ll_pois))

    # every bin's nominal background template is supported by MC (relative stat error <= 20%), except
    # the bottom bin, which takes whatever is left (here the tiny synthetic pool may not reach 20% at all)
    pool = splits["train_s3"].processes["top"]
    sc_b = binned.transform_scores(clf.score_pool(pool, dev))
    hb = np.histogram(sc_b, bins=binned.bin_edges, weights=pool.weights[:, 0])[0]
    hb2 = np.histogram(sc_b, bins=binned.bin_edges, weights=pool.weights[:, 0] ** 2)[0]
    assert np.all(hb > 0) and np.all(np.sqrt(hb2[1:]) <= 0.2 * hb[1:] + 1e-12)


def test_logit_mu_jacobian_and_bounds() -> None:
    import math
    mcfg = ModelConfig(embed_dim=8, flow_num_transforms=2, flow_hidden_dim=16, flow_num_bins=6, context_hidden_dim=16)
    model = PairsModel(11, 16, torch.zeros(2), torch.ones(2), mcfg)
    model.set_theta_stats(
        torch.tensor([0.0, 2.5]),
        torch.tensor([math.pi / math.sqrt(3.0), 4.0]),
        logit_mu=True,
        mu_min=0.0,
        mu_max=10.0,
    )
    model.eval()
    tb = torch.zeros(1, 8)
    cnt = torch.tensor([100], dtype=torch.long)
    with torch.no_grad():
        s = model.sample_from_aggregates(tb, cnt, num_samples=500)
        assert (s[:, :, 0] > 0.0).all() and (s[:, :, 0] < 10.0).all()
        # Check 2D integral over [0, 10] x [-25, 30] is ~1.0
        mu_g = torch.linspace(0.01, 9.99, 60)
        kl_g = torch.linspace(-25.0, 30.0, 60)
        mm, kk = torch.meshgrid(mu_g, kl_g, indexing="ij")
        th = torch.stack([mm.reshape(-1), kk.reshape(-1)], dim=-1)
        lp = model.log_prob_from_aggregates(th, tb.expand(len(th), -1), cnt.expand(len(th)))
        dmu = float(mu_g[1] - mu_g[0])
        dkl = float(kl_g[1] - kl_g[0])
        integral = float(torch.exp(lp).sum().item()) * dmu * dkl
        assert 0.90 < integral < 1.10


def test_sample_logprob_matches_log_prob_from_aggregates_logit_mu() -> None:
    import math
    mcfg = ModelConfig(embed_dim=8, flow_num_transforms=2, flow_hidden_dim=16, flow_num_bins=6, context_hidden_dim=16)
    model = PairsModel(11, 16, torch.zeros(2), torch.ones(2), mcfg)
    model.set_theta_stats(
        torch.tensor([0.0, 2.5]), torch.tensor([math.pi / math.sqrt(3.0), 4.0]),
        logit_mu=True, mu_min=0.0, mu_max=10.0,
    )
    model.eval()
    tb = torch.randn(2, 8)
    cnt = torch.tensor([50, 200], dtype=torch.long)
    with torch.no_grad():
        samples = model.sample_from_aggregates(tb, cnt, num_samples=7)  # (2, 7, 2)
        cond = model.build_context(tb, cnt)
        cond_rep = cond.unsqueeze(1).expand(-1, 7, -1)
        lp_samples = model.log_prob_theta(samples, cond_rep)
        for i in range(2):
            ref = model.log_prob_from_aggregates(
                samples[i], tb[i : i + 1].expand(7, -1), cnt[i : i + 1].expand(7)
            )
            assert torch.allclose(lp_samples[i], ref, atol=1e-4)


def test_stage3_uniform_base_bounds_and_integral(tmp_path: Path) -> None:
    mcfg = ModelConfig(embed_dim=8, flow_num_transforms=2, flow_hidden_dim=16, flow_num_bins=6, context_hidden_dim=16)
    model = PairsModel(11, 16, torch.zeros(2), torch.ones(2), mcfg)
    model.reset_flow_head(uniform_base=True)
    assert model.flow_head.transforms[0].free_boundary_derivatives is True
    assert model.flow_head.transforms[0].out_proj.out_features == 3 * mcfg.flow_num_bins + 1
    model.set_theta_stats(
        torch.tensor([5.0, 2.5]),
        torch.tensor([5.0, 7.5]),
    )
    model.eval()
    tb = torch.zeros(1, 8)
    cnt = torch.tensor([100], dtype=torch.long)
    with torch.no_grad():
        s = model.sample_from_aggregates(tb, cnt, num_samples=500)
        assert (s[:, :, 0] >= 0.0).all() and (s[:, :, 0] <= 10.0).all()
        assert (s[:, :, 1] >= -5.0).all() and (s[:, :, 1] <= 10.0).all()
        # Check 2D integral over [0, 10] x [-5, 10] is ~1.0
        mu_g = torch.linspace(0.05, 9.95, 60)
        kl_g = torch.linspace(-4.95, 9.95, 60)
        mm, kk = torch.meshgrid(mu_g, kl_g, indexing="ij")
        th = torch.stack([mm.reshape(-1), kk.reshape(-1)], dim=-1)
        lp = model.log_prob_from_aggregates(th, tb.expand(len(th), -1), cnt.expand(len(th)))
        dmu = float(mu_g[1] - mu_g[0])
        dkl = float(kl_g[1] - kl_g[0])
        integral = float(torch.exp(lp).sum().item()) * dmu * dkl
        assert 0.90 < integral < 1.10

    cfg = PairsConfig(model=mcfg, prior=PriorConfig(mu_min=0.0, mu_max=10.0, kl_min=-5.0, kl_max=10.0))
    fstats = FeatureStats(
        jet_mean=np.zeros(11, dtype=np.float32),
        jet_std=np.ones(11, dtype=np.float32),
        evt_mean=np.zeros(16, dtype=np.float32),
        evt_std=np.ones(16, dtype=np.float32),
    )
    ckpt_path = tmp_path / "stage3_best.pt"
    save_checkpoint(ckpt_path, model, cfg, fstats)
    loaded, _ = load_checkpoint(ckpt_path, cfg, UniformPrior2D(cfg.prior), torch.device("cpu"))
    assert loaded.flow_head.uniform_base is True


def test_z0_empirical_calibration_and_upper_limits() -> None:
    mu_grid = np.linspace(0.0, 10.0, 401)
    # Exact Gaussian log-likelihood centered at mu_hat = 1.5 with sigma = 0.5
    lp = -0.5 * ((mu_grid[None, :] - 1.5) / 0.5) ** 2
    u95, q0, z0_raw = compute_mu_upper_limits_and_q0(lp, mu_grid, cred_level=0.95)
    assert np.isclose(z0_raw[0], 3.0, atol=1e-3)
    assert np.isclose(q0[0], 9.0, atol=1e-3)
    # 95% quantile of N(1.5, 0.5^2) truncated to >=0 is ~1.5 + 1.645 * 0.5 = 2.322
    assert 2.25 < u95[0] < 2.40

    # Empirical calibration removes a positive boundary/offset bias in q0_null
    rng = np.random.default_rng(42)
    z_null = rng.normal(1.2, 1.0, size=2000)
    q0_null = np.maximum(z_null, 0.0) ** 2
    _, z0_cal_null = calibrate_discovery_significance(q0_null, q0_null)
    assert abs(float(np.median(z0_cal_null))) < 0.10
    assert -1.15 < float(np.quantile(z0_cal_null, 0.16)) < -0.85
    assert 0.85 < float(np.quantile(z0_cal_null, 0.84)) < 1.15

    z_sig = rng.normal(3.0, 1.0, size=500)
    q0_sig = np.maximum(z_sig, 0.0) ** 2
    p0_sig, z0_cal_sig = calibrate_discovery_significance(q0_sig, q0_null)
    assert np.all((p0_sig > 0.0) & (p0_sig < 1.0))
    assert 1.6 < float(np.median(z0_cal_sig)) < 2.0



def test_tilted_mu_prior_density_and_weights() -> None:
    pcfg = PriorConfig(mu_min=0.0, mu_max=10.0, kl_min=-5.0, kl_max=10.0)
    tp = TiltedMuPrior(pcfg, frac=0.5, scale=1.5)
    th = tp.sample(400_000, np.random.default_rng(0))
    assert th.shape == (400_000, 2) and tp.in_bounds(th).all()
    # mu histogram matches the exact bin integrals of pi_train (pulls), and pi_train = pi_target / exp(log_w)
    edges = np.linspace(0.0, 10.0, 11)
    counts, _ = np.histogram(th[:, 0].astype(np.float64), bins=edges)
    cdf = 0.5 * edges / 10.0 + 0.5 * (1.0 - np.exp(-edges / 1.5)) / (1.0 - np.exp(-10.0 / 1.5))
    expected = len(th) * np.diff(cdf)
    assert np.all(np.abs(counts - expected) / np.sqrt(expected) < 5.0)
    x = np.linspace(0.0, 10.0, 7)
    pi_tr = 0.5 / 10.0 + 0.5 * np.exp(-x / 1.5) / (1.5 * (1.0 - np.exp(-10.0 / 1.5)))
    assert np.allclose(np.exp(mu_tilt_log_weight(x, 0.0, 10.0, 0.5, 1.5)), 0.1 / pi_tr)
    # kappa_lambda untouched; importance weights pi_target / pi_train average to 1 and recover uniform mu
    assert abs(th[:, 1].mean() - 2.5) < 0.03
    w = np.exp(mu_tilt_log_weight(th[:, 0], 0.0, 10.0, 0.5, 1.5))
    assert abs(w.mean() - 1.0) < 0.01 and w.max() <= 1.0 / (1.0 - 0.5) + 1e-9
    hw, _ = np.histogram(th[:, 0].astype(np.float64), bins=edges, weights=w, density=True)
    assert np.allclose(hw, 0.1, rtol=0.03)
    # torch and numpy branches agree
    mu_t = torch.linspace(0.0, 10.0, 11)
    assert np.allclose(mu_tilt_log_weight(mu_t, 0.0, 10.0, 0.5, 1.5).numpy(), mu_tilt_log_weight(mu_t.numpy(), 0.0, 10.0, 0.5, 1.5), atol=1e-6)


def test_mu_tilted_model_logprob_sampling_and_checkpoint(tmp_path: Path) -> None:
    mcfg = ModelConfig(embed_dim=8, flow_num_transforms=2, flow_hidden_dim=16, flow_num_bins=6, context_hidden_dim=16)
    pcfg = PriorConfig(mu_min=0.0, mu_max=10.0, kl_min=-5.0, kl_max=10.0)
    prior = UniformPrior2D(pcfg)
    torch.manual_seed(0)
    model = PairsModel(11, 16, torch.tensor(prior.mean, dtype=torch.float32), torch.tensor(prior.std, dtype=torch.float32), mcfg)
    model.eval()
    tb = torch.randn(2, 8)
    cnt = torch.tensor([50, 200], dtype=torch.long)
    th = torch.tensor([[0.0, 1.0], [1.0, 1.0], [5.0, -2.0]])
    with torch.no_grad():
        ctx = model.build_context(tb[:1], cnt[:1]).expand(3, -1)
        # untilted: target == flow, log Z == 0, NLL unchanged
        assert not model.is_mu_tilted
        assert torch.equal(model.log_prob_theta(th, ctx), model.log_prob_theta_train(th, ctx))
        _, lz0 = model.sample_from_aggregates(tb, cnt, num_samples=5, return_log_z=True)
        assert torch.all(lz0 == 0)
        lp_train = model.log_prob_theta_train(th, ctx)

        model.set_mu_tilt(0.5, 1.5, 0.0, 10.0)
        assert model.is_mu_tilted
        diff = model.log_prob_theta(th, ctx) - model.log_prob_theta_train(th, ctx)
        ref = torch.from_numpy(mu_tilt_log_weight(th[:, 0].numpy(), 0.0, 10.0, 0.5, 1.5)).float()
        assert torch.allclose(diff, ref, atol=1e-5)
        assert torch.allclose(model.log_prob_theta_train(th, ctx), lp_train)  # training objective untouched
        assert torch.allclose(model.nll_from_aggregates(th, tb[:1].expand(3, -1), cnt[:1].expand(3)), -lp_train, atol=1e-5)

        # SIR samples follow the normalised target density exp(log_prob_theta - log Z): compare mu means
        torch.manual_seed(1)
        s, lz = model.sample_from_aggregates(tb[:1], cnt[:1], num_samples=20_000, return_log_z=True)
        mu_g = torch.linspace(-15.0, 25.0, 801)
        kl_g = torch.linspace(-25.0, 30.0, 221)
        mm, kk = torch.meshgrid(mu_g, kl_g, indexing="ij")
        grid = torch.stack([mm.reshape(-1), kk.reshape(-1)], dim=-1)
        c = model.build_context(tb[:1], cnt[:1]).expand(len(grid), -1)
        p = torch.exp(model.log_prob_theta(grid, c) - lz[0]).reshape(801, 221)
        d = float((mu_g[1] - mu_g[0]) * (kl_g[1] - kl_g[0]))
        assert abs(float(p.sum()) * d - 1.0) < 0.05  # log Z normalises the corrected density
        mu_mean_grid = float((p.sum(1) * mu_g).sum() / p.sum())
        assert abs(float(s[0, :, 0].mean()) - mu_mean_grid) < 0.1

    # tilt survives a checkpoint round trip; pre-tilt checkpoints load as untilted
    cfg = PairsConfig(model=mcfg, prior=pcfg)
    fstats = FeatureStats(np.zeros(11, np.float32), np.ones(11, np.float32), np.zeros(16, np.float32), np.ones(16, np.float32))
    save_checkpoint(tmp_path / "t.pt", model, cfg, fstats)
    loaded, _ = load_checkpoint(tmp_path / "t.pt", cfg, prior, torch.device("cpu"))
    assert loaded.is_mu_tilted and torch.allclose(loaded.mu_tilt, torch.tensor([0.5, 1.5]))
    ck = torch.load(tmp_path / "t.pt", weights_only=False)
    del ck["model_state_dict"]["mu_tilt"]
    torch.save(ck, tmp_path / "old.pt")
    old, _ = load_checkpoint(tmp_path / "old.pt", cfg, prior, torch.device("cpu"))
    assert not old.is_mu_tilted
