"""Reference posteriors and classifier-based baselines to compare PAIRS against.

Everything here is "library" code used by ``run_benchmarks.py``, ``run_binned_classifier.py``,
``check_llr_embedding.py`` and (for the importance sampler) Stage 1 in ``stages.py``.

Grid-posterior baselines (all use ``evaluate_grid_posteriors`` to turn a log-likelihood on an
(n_mu, n_kl) grid into normalised posteriors and ``EvaluationResults``; all expect test datasets
from ``sample_full_test_sets``):
  * ``evaluate_rate_only_baseline``: exact Poisson posterior p(theta | N), no kinematics;
  * ``BinnedLikelihoodModel``: Poisson likelihood in (m_bbtt, m_bb) bins from MC templates;
  * ``SingleEventNREOracle`` + ``train_nre_oracle`` + ``evaluate_nre_oracle_sets``: N=1 neural
    ratio estimator, summed over events (valid in the stat-only setting where events are
    conditionally independent given theta).

Classifier-based tools:
  * ``NominalClassifier`` / ``train_nominal_classifier``: 50/50 HH(kl=1)-vs-background classifier
    whose logit estimates ln(p_s/p_b) at nominal nuisances;
  * ``NominalClassifierImportanceSampler``: wraps it as a Stage 1 per-event importance scorer;
  * ``BinnedClassifierNuisanceModel``: binned Poisson likelihood in ln(1+s/b) of the classifier
    score, with nuisance-marginalised templates and a moment-matched Gamma-Poisson MC-stat term
    (not an exact Barlow-Beeston treatment).

Grids: ``mu_grid`` and ``kl_grid`` are uniform over the prior, posteriors have shape
(n_sets, n_mu, n_kl) and are normalised with trapezoid weights.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from pathlib import Path

import numpy as np
from scipy.special import gammaln, logsumexp
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig
from .data import EventBatch, FeatureStats, SplitDataset, SplitProcessPool, masses_from_invariants
from .metrics import (
    EvaluationResults,
    compute_empirical_coverage_1d,
    compute_empirical_coverage_2d_hpd,
)
from .models import PerEventEmbedder, ResidualMLPBlock
from .physics import (
    NuisanceModel,
    ProcessSampler,
    UniformPrior2D,
    EventSource,
    hh_reweight_coefficients,
)


def make_theta_grid(
    prior: UniformPrior2D,
    n_mu: int = 81,
    n_kl: int = 91,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (mu_grid, kl_grid, theta_mesh) over the 2D uniform prior."""
    mu_grid = np.linspace(prior.low[0], prior.high[0], n_mu, dtype=np.float64)
    kl_grid = np.linspace(prior.low[1], prior.high[1], n_kl, dtype=np.float64)
    mm, kk = np.meshgrid(mu_grid, kl_grid, indexing="ij")
    theta_mesh = np.stack([mm, kk], axis=-1)  # (n_mu, n_kl, 2)
    return mu_grid, kl_grid, theta_mesh


def _bilinear_interp_grid(
    values_grid: np.ndarray,
    theta: np.ndarray,
    mu_grid: np.ndarray,
    kl_grid: np.ndarray,
) -> np.ndarray:
    """Bilinearly interpolate (B, G_mu, G_kl) grid values at theta (B, 2)."""
    n_mu = len(mu_grid)
    n_kl = len(kl_grid)
    d_mu = mu_grid[1] - mu_grid[0]
    d_kl = kl_grid[1] - kl_grid[0]

    u = np.clip((theta[:, 0] - mu_grid[0]) / d_mu, 0.0, n_mu - 1.0 - 1e-9)
    v = np.clip((theta[:, 1] - kl_grid[0]) / d_kl, 0.0, n_kl - 1.0 - 1e-9)
    i0 = np.floor(u).astype(np.int64)
    j0 = np.floor(v).astype(np.int64)
    du = u - i0
    dv = v - j0

    b_idx = np.arange(theta.shape[0])
    v00 = values_grid[b_idx, i0, j0]
    v10 = values_grid[b_idx, i0 + 1, j0]
    v01 = values_grid[b_idx, i0, j0 + 1]
    v11 = values_grid[b_idx, i0 + 1, j0 + 1]
    return (
        (1.0 - du) * (1.0 - dv) * v00
        + du * (1.0 - dv) * v10
        + (1.0 - du) * dv * v01
        + du * dv * v11
    )


def evaluate_grid_posteriors(
    log_lik_grid: np.ndarray,
    theta_true: np.ndarray,
    n_events: np.ndarray,
    prior: UniformPrior2D,
    mu_grid: np.ndarray,
    kl_grid: np.ndarray,
    num_samples: int = 1000,
    num_acauc_levels: int = 100,
    rng: np.random.Generator | None = None,
) -> tuple[EvaluationResults, np.ndarray]:
    """Normalise grid log-likelihoods into posteriors (flat prior) and score them against ``theta_true``.

    Args:
        log_lik_grid: (n_sets, n_mu, n_kl) log p(X | theta) up to a constant.
        theta_true: (n_sets, 2) true (mu, kl) used for NLL / RMAE / coverage.
        n_events: (n_sets,) event counts (stored in the results).
        mu_grid, kl_grid: uniform grids matching the last two axes of ``log_lik_grid``.
        num_samples: posterior samples per set for point estimates and coverage.

    Returns ``(EvaluationResults, log_post_grid)`` with ``log_post_grid`` of shape (n_sets, n_mu, n_kl).
    """
    if rng is None:
        rng = np.random.default_rng(0)

    n_test, n_mu, n_kl = log_lik_grid.shape
    d_mu = float(mu_grid[1] - mu_grid[0])
    d_kl = float(kl_grid[1] - kl_grid[0])
    cell_area = d_mu * d_kl

    # Trapezoid weights for accurate continuous normalization on the grid
    w_mu = np.ones(n_mu, dtype=np.float64)
    w_mu[0] = 0.5
    w_mu[-1] = 0.5
    w_kl = np.ones(n_kl, dtype=np.float64)
    w_kl[0] = 0.5
    w_kl[-1] = 0.5
    log_quad_w = np.log(np.outer(w_mu, w_kl) * cell_area)

    log_unnorm = log_lik_grid.astype(np.float64)
    log_z = logsumexp(log_unnorm + log_quad_w[None, :, :], axis=(1, 2), keepdims=True)
    log_post_grid = log_unnorm - log_z  # continuous log density p(theta | X)
    post_weights = np.exp(log_post_grid + log_quad_w[None, :, :])
    post_weights = post_weights / np.sum(post_weights, axis=(1, 2), keepdims=True)

    # Test NLL at theta_true via bilinear interpolation of log_post_grid
    true_logp = _bilinear_interp_grid(log_post_grid, theta_true, mu_grid, kl_grid)
    test_nll = float(-np.mean(true_logp))

    # Moments from grid
    mm, kk = np.meshgrid(mu_grid, kl_grid, indexing="ij")
    mean_mu = np.sum(post_weights * mm[None, :, :], axis=(1, 2))
    mean_kl = np.sum(post_weights * kk[None, :, :], axis=(1, 2))
    theta_mean = np.stack([mean_mu, mean_kl], axis=-1)

    var_mu = np.sum(post_weights * (mm[None, :, :] - mean_mu[:, None, None]) ** 2, axis=(1, 2))
    var_kl = np.sum(post_weights * (kk[None, :, :] - mean_kl[:, None, None]) ** 2, axis=(1, 2))
    theta_std = np.sqrt(np.maximum(np.stack([var_mu, var_kl], axis=-1), 1e-12))

    # Draw categorical grid samples + sub-cell jitter for ACAUC
    flat_probs = post_weights.reshape(n_test, -1)
    samples = np.empty((n_test, num_samples, 2), dtype=np.float64)
    sample_logp = np.empty((n_test, num_samples), dtype=np.float64)

    for j in range(n_test):
        cdf = np.cumsum(flat_probs[j])
        cdf[-1] = 1.0
        idx = np.searchsorted(cdf, rng.uniform(0.0, 1.0, size=num_samples), side="right")
        idx = np.clip(idx, 0, n_mu * n_kl - 1)
        i_m = idx // n_kl
        i_k = idx % n_kl
        s_mu = np.clip(mu_grid[i_m] + rng.uniform(-0.5 * d_mu, 0.5 * d_mu, size=num_samples), prior.low[0], prior.high[0])
        s_kl = np.clip(kl_grid[i_k] + rng.uniform(-0.5 * d_kl, 0.5 * d_kl, size=num_samples), prior.low[1], prior.high[1])
        samples[j, :, 0] = s_mu
        samples[j, :, 1] = s_kl
        sample_logp[j] = log_post_grid[j, i_m, i_k]

    mae_mu = float(np.mean(np.abs(theta_mean[:, 0] - theta_true[:, 0])))
    mae_kl = float(np.mean(np.abs(theta_mean[:, 1] - theta_true[:, 1])))
    rmae_mu = mae_mu / float(prior.ranges[0])
    rmae_kl = mae_kl / float(prior.ranges[1])

    alpha_grid = np.linspace(0.0, 1.0, num_acauc_levels)
    cov_2d, acauc_2d = compute_empirical_coverage_2d_hpd(sample_logp, true_logp, alpha_grid)
    cov_mu, acauc_mu = compute_empirical_coverage_1d(samples[:, :, 0], theta_true[:, 0], alpha_grid)
    cov_kl, acauc_kl = compute_empirical_coverage_1d(samples[:, :, 1], theta_true[:, 1], alpha_grid)

    results = EvaluationResults(
        test_nll=test_nll,
        prior_nll=prior.prior_nll,
        mae_mu=mae_mu,
        mae_kl=mae_kl,
        rmae_mu=rmae_mu,
        rmae_kl=rmae_kl,
        rmae_mean=0.5 * (rmae_mu + rmae_kl),
        acauc_2d_hpd=acauc_2d,
        acauc_mu_marginal=acauc_mu,
        acauc_kl_marginal=acauc_kl,
        alpha_grid=alpha_grid,
        cov_2d_hpd=cov_2d,
        cov_mu_marginal=cov_mu,
        cov_kl_marginal=cov_kl,
        theta_true=theta_true,
        theta_mean=theta_mean,
        theta_std=theta_std,
        n_events=n_events,
    )
    return results, log_post_grid


def evaluate_rate_only_baseline(
    sampler: ProcessSampler,
    prior: UniformPrior2D,
    theta_true: np.ndarray,
    n_events: np.ndarray,
    n_mu: int = 81,
    n_kl: int = 91,
    num_samples: int = 1000,
    num_acauc_levels: int = 100,
    rng: np.random.Generator | None = None,
) -> tuple[EvaluationResults, np.ndarray, np.ndarray, np.ndarray]:
    """Exact Poisson-rate-only posterior p(theta | N) with expected yield Lambda(theta) = B + mu * S(kl).

    Uses the sampler's nominal yields (no nuisances). Returns
    ``(EvaluationResults, log_post_grid, mu_grid, kl_grid)``.
    """
    mu_grid, kl_grid, theta_mesh = make_theta_grid(prior, n_mu=n_mu, n_kl=n_kl)
    y_bkg = sampler.total_bkg_yield(None)
    y_hh = sampler.hh_expected_yield(theta_mesh[..., 0], theta_mesh[..., 1], None)
    lam_grid = np.maximum(y_bkg + y_hh, 1e-12)  # (n_mu, n_kl)

    n_arr = np.asarray(n_events, dtype=np.float64)[:, None, None]
    log_lik_grid = n_arr * np.log(lam_grid[None, :, :]) - lam_grid[None, :, :] - gammaln(n_arr + 1.0)
    results, log_post_grid = evaluate_grid_posteriors(
        log_lik_grid=log_lik_grid,
        theta_true=theta_true,
        n_events=n_events,
        prior=prior,
        mu_grid=mu_grid,
        kl_grid=kl_grid,
        num_samples=num_samples,
        num_acauc_levels=num_acauc_levels,
        rng=rng,
    )
    return results, log_post_grid, mu_grid, kl_grid


@dataclass
class SampledEventDatasetBatch:
    """Collection of sampled full-luminosity datasets for exact likelihood benchmarking."""

    theta: np.ndarray  # (n_sets, 2)
    n_events: np.ndarray  # (n_sets,)
    n_hh: np.ndarray  # (n_sets,)
    m_bbtt: list[np.ndarray]  # length n_sets
    m_bb: list[np.ndarray]  # length n_sets
    proc_indices: list[dict[str, np.ndarray]]  # length n_sets: proc_name -> event indices in split


def _unstd_m_bbtt_m_bb(evt_features: np.ndarray, stats: FeatureStats) -> tuple[np.ndarray, np.ndarray]:
    """Recover physical (m_bbtt, m_bb) in GeV from standardized SplitProcessPool.evt_features."""
    if stats.mode == "p3":
        x = evt_features[:, :2].astype(np.float64) * stats.evt_std[:2].astype(np.float64) + stats.evt_mean[:2].astype(np.float64)
        return x[:, 0], x[:, 1]
    m_bbtt = (evt_features[:, 1].astype(np.float64) * float(stats.evt_std[1]) + float(stats.evt_mean[1])) * 300.0
    m_bb = (evt_features[:, 2].astype(np.float64) * float(stats.evt_std[2]) + float(stats.evt_mean[2])) * 125.0
    return m_bbtt, m_bb


def _pool_m_bbtt_m_bb(
    pool: SplitProcessPool, stats: FeatureStats, idx: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Physical (m_bbtt, m_bb) in GeV of events ``idx`` of ``pool`` (from its raw invariants when present)."""
    if pool.invariants is not None:
        m = masses_from_invariants(pool.invariants if idx is None else pool.invariants[idx])
        return m[:, 0], m[:, 1]
    return _unstd_m_bbtt_m_bb(pool.evt_features if idx is None else pool.evt_features[idx], stats)


def sample_full_test_sets(
    sampler: ProcessSampler,
    prior: UniformPrior2D,
    feature_stats: FeatureStats,
    n_sets: int,
    rng: np.random.Generator,
    fixed_theta: np.ndarray | None = None,
) -> SampledEventDatasetBatch:
    """Sample ``n_sets`` full-luminosity datasets (Poisson counts per process) from ``sampler``'s split.

    theta ~ prior unless ``fixed_theta`` (n, 2) is given (then ``n_sets`` is taken from it). Keeps the
    drawn event indices per process so that different methods (PAIRS embeddings, binned fits,
    NRE oracle) can be evaluated on exactly the same events.
    """
    if fixed_theta is not None:
        thetas = np.asarray(fixed_theta, dtype=np.float32)
        n_sets = len(thetas)
    else:
        thetas = prior.sample(n_sets, rng=rng)

    n_events = np.zeros(n_sets, dtype=np.int64)
    n_hh_arr = np.zeros(n_sets, dtype=np.int64)
    m_bbtt_list: list[np.ndarray] = []
    m_bb_list: list[np.ndarray] = []
    proc_indices_list: list[dict[str, np.ndarray]] = []

    for j in range(n_sets):
        mu = float(thetas[j, 0])
        kl = float(thetas[j, 1])
        m_bbtt_parts = []
        m_bb_parts = []
        idx_map: dict[str, np.ndarray] = {}

        for b in sampler.backgrounds:
            lam_b = sampler.bkg_yields[b]
            n_b = int(rng.poisson(lam_b)) if lam_b > 0.0 else 0
            idx_b = sampler._draw_process_indices(b, n_b, kl, rng)
            idx_map[b] = idx_b
            if n_b > 0:
                m1, m2 = _pool_m_bbtt_m_bb(sampler.split.processes[b], feature_stats, idx_b)
                m_bbtt_parts.append(m1)
                m_bb_parts.append(m2)

        lam_s = float(sampler.hh_expected_yield(mu, kl, None))
        n_s = int(rng.poisson(max(lam_s, 0.0))) if lam_s > 0.0 else 0
        idx_s = sampler._draw_process_indices(sampler.signal, n_s, kl, rng)
        idx_map[sampler.signal] = idx_s
        if n_s > 0:
            m1, m2 = _pool_m_bbtt_m_bb(sampler.split.processes[sampler.signal], feature_stats, idx_s)
            m_bbtt_parts.append(m1)
            m_bb_parts.append(m2)

        n_tot = sum(len(v) for v in idx_map.values())
        n_events[j] = n_tot
        n_hh_arr[j] = n_s
        proc_indices_list.append(idx_map)
        if n_tot > 0:
            m_bbtt_list.append(np.concatenate(m_bbtt_parts).astype(np.float64))
            m_bb_list.append(np.concatenate(m_bb_parts).astype(np.float64))
        else:
            m_bbtt_list.append(np.empty(0, dtype=np.float64))
            m_bb_list.append(np.empty(0, dtype=np.float64))

    return SampledEventDatasetBatch(
        theta=thetas,
        n_events=n_events,
        n_hh=n_hh_arr,
        m_bbtt=m_bbtt_list,
        m_bb=m_bb_list,
        proc_indices=proc_indices_list,
    )


class BinnedLikelihoodModel:
    """2D binned Poisson likelihood over (m_bbtt, m_bb) built from MC templates.

    Templates come from ``sampler``'s split at nominal nuisances (default edges in GeV:
    m_bbtt [200, 275, 350, 450, 600, 850, inf), m_bb from ``m_bb_edges``). The HH template is
    reweighted to any kl with the exact quadratic.
    """

    def __init__(
        self,
        sampler: ProcessSampler,
        feature_stats: FeatureStats,
        m_bbtt_edges: np.ndarray | None = None,
        m_bb_edges: np.ndarray | None = None,
        eps: float = 1e-6,
    ) -> None:
        self.m_bbtt_edges = (
            m_bbtt_edges
            if m_bbtt_edges is not None
            else np.array([200.0, 275.0, 350.0, 450.0, 600.0, 850.0, 1e6], dtype=np.float64)
        )
        self.m_bb_edges = (
            m_bb_edges
            if m_bb_edges is not None
            else np.array([75.0, 100.0, 135.0, 150.0], dtype=np.float64)
        )
        self.eps = eps
        n_b1 = len(self.m_bbtt_edges) - 1
        n_b2 = len(self.m_bb_edges) - 1

        self.bkg_hist = np.zeros((n_b1, n_b2), dtype=np.float64)
        for b in sampler.backgrounds:
            pool = sampler.split.processes[b]
            m1, m2 = _pool_m_bbtt_m_bb(pool, feature_stats)
            h, _, _ = np.histogram2d(
                m1, m2, bins=[self.m_bbtt_edges, self.m_bb_edges], weights=pool.weights[:, 0]
            )
            self.bkg_hist += h

        sig = sampler.split.processes[sampler.signal]
        m1_s, m2_s = _pool_m_bbtt_m_bb(sig, feature_stats)
        w_s = sampler.hh_weights
        self.hh_hists = np.stack(
            [
                np.histogram2d(m1_s, m2_s, bins=[self.m_bbtt_edges, self.m_bb_edges], weights=w_s[:, c])[0]
                for c in range(3)
            ],
            axis=0,
        )  # (3, n_b1, n_b2)

    def expected_hists_grid(self, mu_grid: np.ndarray, kl_grid: np.ndarray) -> np.ndarray:
        """Return expected bin yields of shape (n_mu, n_kl, n_bins)."""
        c_nom, c_kl0, c_kl2 = hh_reweight_coefficients(kl_grid)
        hh_kl = (
            c_nom[:, None, None] * self.hh_hists[0][None, :, :]
            + c_kl0[:, None, None] * self.hh_hists[1][None, :, :]
            + c_kl2[:, None, None] * self.hh_hists[2][None, :, :]
        )  # (n_kl, n_b1, n_b2)
        lam = self.bkg_hist[None, None, :, :] + mu_grid[:, None, None, None] * hh_kl[None, :, :, :]
        lam = np.maximum(lam, self.eps)
        return lam.reshape(len(mu_grid), len(kl_grid), -1)

    def evaluate(
        self,
        datasets: SampledEventDatasetBatch,
        prior: UniformPrior2D,
        n_mu: int = 81,
        n_kl: int = 91,
        num_samples: int = 1000,
        num_acauc_levels: int = 100,
        rng: np.random.Generator | None = None,
    ) -> tuple[EvaluationResults, np.ndarray, np.ndarray, np.ndarray]:
        """Histogram each dataset in (m_bbtt, m_bb) and score the Poisson posterior on a prior grid.

        Returns ``(EvaluationResults, log_post_grid, mu_grid, kl_grid)``.
        """
        mu_grid, kl_grid, _ = make_theta_grid(prior, n_mu=n_mu, n_kl=n_kl)
        lam_flat = self.expected_hists_grid(mu_grid, kl_grid)  # (n_mu, n_kl, n_bins)
        log_lam = np.log(lam_flat)
        sum_lam = np.sum(lam_flat, axis=-1)  # (n_mu, n_kl)

        n_sets = len(datasets.theta)
        obs_counts = np.zeros((n_sets, lam_flat.shape[-1]), dtype=np.float64)
        for j in range(n_sets):
            if datasets.n_events[j] > 0:
                h, _, _ = np.histogram2d(
                    datasets.m_bbtt[j],
                    datasets.m_bb[j],
                    bins=[self.m_bbtt_edges, self.m_bb_edges],
                )
                obs_counts[j] = h.reshape(-1)

        # (n_sets, n_mu, n_kl)
        log_lik_grid = np.einsum("bk,ijk->bij", obs_counts, log_lam) - sum_lam[None, :, :]
        results, log_post_grid = evaluate_grid_posteriors(
            log_lik_grid=log_lik_grid,
            theta_true=datasets.theta,
            n_events=datasets.n_events,
            prior=prior,
            mu_grid=mu_grid,
            kl_grid=kl_grid,
            num_samples=num_samples,
            num_acauc_levels=num_acauc_levels,
            rng=rng,
        )
        return results, log_post_grid, mu_grid, kl_grid


class SingleEventNREOracle(nn.Module):
    """N=1 Neural Ratio Estimator log r(x | theta) = log p(x | theta) - log p_ref(x).

    Reuses PerEventEmbedder from models.py so feature encoding matches PAIRS.
    """

    def __init__(
        self,
        jet_feat_dim: int,
        evt_feat_dim: int,
        theta_mean: np.ndarray,
        theta_std: np.ndarray,
        cfg: ModelConfig,
    ) -> None:
        super().__init__()
        self.embedder = PerEventEmbedder(jet_feat_dim, evt_feat_dim, cfg)
        d = cfg.embed_dim
        self.theta_net = nn.Sequential(
            nn.Linear(2, 64),
            nn.SiLU(),
            nn.Linear(64, d),
        )
        self.head = nn.Sequential(
            nn.Linear(2 * d, 128),
            nn.SiLU(),
            ResidualMLPBlock(128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )
        self.register_buffer("theta_mean", torch.tensor(theta_mean, dtype=torch.float32))
        self.register_buffer("theta_std", torch.tensor(theta_std, dtype=torch.float32))

    def encode_events(
        self,
        jet_feats: torch.Tensor,
        jet_mask: torch.Tensor,
        evt_feats: torch.Tensor,
    ) -> torch.Tensor:
        """Per-event embedding t(x), shape (B, embed_dim)."""
        return self.embedder(jet_feats, jet_mask, evt_feats)

    def forward_from_embeddings(self, emb: torch.Tensor, theta_phys: torch.Tensor) -> torch.Tensor:
        """Logit of the ratio classifier for embeddings ``emb`` (B, d) and physical theta (B, 2); shape (B,)."""
        th_std = (theta_phys - self.theta_mean) / self.theta_std
        th_emb = self.theta_net(th_std)
        return self.head(torch.cat([emb, th_emb], dim=-1)).squeeze(-1)


def _sample_single_events_from_thetas(
    sampler: ProcessSampler,
    thetas: np.ndarray,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample one event x_i ~ p(x | theta_i) for each row in thetas (B, 2)."""
    batch_size = len(thetas)
    set_sizes = np.ones(batch_size, dtype=np.int64)
    jf, jm, ef = sampler.sample_small_sets_batch(thetas, set_sizes, rng)
    return jf[:, 0], jm[:, 0], ef[:, 0]


def train_nre_oracle(
    train_split: SplitDataset,
    val_split: SplitDataset,
    prior: UniformPrior2D,
    feature_stats: FeatureStats,
    cfg: ModelConfig,
    device: torch.device,
    hh_k_factor: float = 1.0,
    epochs: int = 15,
    batches_per_epoch: int = 120,
    batch_size: int = 512,
    lr: float = 5e-4,
    seed: int = 123,
    mu_max_train: float | None = None,
    augment: bool = False,
) -> SingleEventNREOracle:
    """Train N=1 NRE oracle distinguishing (x, theta) ~ p(x|theta)p(theta) vs p_ref(x)p(theta).

    mu_max_train=None uses prior.mu_max (the analysis prior range).
    """
    train_sampler = ProcessSampler(train_split, hh_k_factor=hh_k_factor, augment=augment)
    val_sampler = ProcessSampler(val_split, hh_k_factor=hh_k_factor, feature_stats=train_sampler.feature_stats)

    model = SingleEventNREOracle(
        jet_feat_dim=train_sampler.source.jet_dim,
        evt_feat_dim=train_sampler.source.evt_dim,
        theta_mean=prior.mean,
        theta_std=prior.std,
        cfg=cfg,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    rng = np.random.default_rng(seed)

    # Reference mixture p_ref(x): uniform marginal over the training prior
    def sample_pair_batch(smp: ProcessSampler, bs: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        th_pos = prior.sample(bs, rng=rng, mu_max_override=mu_max_train)
        th_ref = prior.sample(bs, rng=rng, mu_max_override=mu_max_train)
        jf_p, jm_p, ef_p = _sample_single_events_from_thetas(smp, th_pos, rng)
        jf_n, jm_n, ef_n = _sample_single_events_from_thetas(smp, th_ref, rng)
        jf = torch.cat([jf_p, jf_n], dim=0)
        jm = torch.cat([jm_p, jm_n], dim=0)
        ef = torch.cat([ef_p, ef_n], dim=0)
        th = torch.from_numpy(np.concatenate([th_pos, th_pos], axis=0)).float()
        y = torch.cat([torch.ones(bs), torch.zeros(bs)], dim=0)
        return jf, jm, ef, th, y

    val_batch = sample_pair_batch(val_sampler, 4096)
    best_val = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for _ in range(batches_per_epoch):
            jf, jm, ef, th, y = sample_pair_batch(train_sampler, batch_size)
            jf, jm, ef, th, y = jf.to(device), jm.to(device), ef.to(device), th.to(device), y.to(device)
            emb = model.encode_events(jf, jm, ef)
            logits = model.forward_from_embeddings(emb, th)
            loss = F.binary_cross_entropy_with_logits(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss += float(loss.item())

        model.eval()
        with torch.no_grad():
            jf, jm, ef, th, y = [t.to(device) for t in val_batch]
            emb = model.encode_events(jf, jm, ef)
            val_loss = float(F.binary_cross_entropy_with_logits(model.forward_from_embeddings(emb, th), y).item())
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"[NRE Oracle] Epoch {epoch:02d}/{epochs} | train_bce={tr_loss / batches_per_epoch:.4f} | val_bce={val_loss:.4f}")

    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def evaluate_nre_oracle_sets(
    oracle: SingleEventNREOracle,
    test_sampler: ProcessSampler,
    datasets: SampledEventDatasetBatch,
    prior: UniformPrior2D,
    device: torch.device,
    n_mu: int = 81,
    n_kl: int = 91,
    num_samples: int = 1000,
    num_acauc_levels: int = 100,
    rng: np.random.Generator | None = None,
) -> tuple[EvaluationResults, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact unbinned N=1 NRE log-likelihood sum_i log r(x_i | theta) + log Pois(N | Lambda(theta))."""
    oracle.eval()
    mu_grid, kl_grid, theta_mesh = make_theta_grid(prior, n_mu=n_mu, n_kl=n_kl)
    y_bkg = test_sampler.total_bkg_yield(None)
    y_hh = test_sampler.hh_expected_yield(theta_mesh[..., 0], theta_mesh[..., 1], None)
    lam_grid = np.maximum(y_bkg + y_hh, 1e-12)

    # Pre-embed every unique test MC event once
    proc_embs: dict[str, torch.Tensor] = {}
    for pname in test_sampler.split.processes:
        embs = []
        for _, jf, jm, ef in test_sampler.source.iter_inputs(pname, 2048):
            t = [torch.from_numpy(a).to(device) for a in (jf, jm, ef)]
            embs.append(oracle.encode_events(*t).cpu())
        proc_embs[pname] = torch.cat(embs, dim=0) if embs else torch.empty(0, oracle.embedder.out_proj.out_features)

    # Precompute theta_net outputs on the 2D grid: (G, d)
    theta_flat = torch.from_numpy(theta_mesh.reshape(-1, 2)).float().to(device)
    th_std = (theta_flat - oracle.theta_mean) / oracle.theta_std
    th_emb = oracle.theta_net(th_std)  # (G, d)
    n_grid = theta_flat.shape[0]

    # Precompute log r(x | theta_grid) once per unique test MC event
    proc_logits: dict[str, np.ndarray] = {}
    for pname, embs_cpu in proc_embs.items():
        n_p = embs_cpu.shape[0]
        if n_p == 0:
            proc_logits[pname] = np.empty((0, n_grid), dtype=np.float64)
            continue
        chunks = []
        for s in range(0, n_p, 256):
            eb = embs_cpu[s : s + 256].to(device)
            m = eb.shape[0]
            eb_exp = eb.unsqueeze(1).expand(m, n_grid, -1)
            th_exp = th_emb.unsqueeze(0).expand(m, n_grid, -1)
            logits = oracle.head(torch.cat([eb_exp, th_exp], dim=-1)).squeeze(-1)  # (m, G)
            chunks.append(logits.cpu().numpy().astype(np.float64))
        proc_logits[pname] = np.concatenate(chunks, axis=0)

    n_sets = len(datasets.theta)
    log_lik_grid = np.empty((n_sets, n_mu, n_kl), dtype=np.float64)

    for j in range(n_sets):
        n_tot = float(datasets.n_events[j])
        log_pois = n_tot * np.log(lam_grid) - lam_grid - gammaln(n_tot + 1.0)
        sum_log_r = np.zeros(n_grid, dtype=np.float64)
        for pname, idxs in datasets.proc_indices[j].items():
            if len(idxs) > 0:
                sum_log_r += proc_logits[pname][idxs].sum(axis=0)

        log_lik_grid[j] = log_pois + sum_log_r.reshape(n_mu, n_kl)

    results, log_post_grid = evaluate_grid_posteriors(
        log_lik_grid=log_lik_grid,
        theta_true=datasets.theta,
        n_events=datasets.n_events,
        prior=prior,
        mu_grid=mu_grid,
        kl_grid=kl_grid,
        num_samples=num_samples,
        num_acauc_levels=num_acauc_levels,
        rng=rng,
    )
    return results, log_post_grid, mu_grid, kl_grid


class NominalClassifier(nn.Module):
    """50-50 signal-vs-background binary classifier whose logit estimates ln(p_s / p_b)."""

    def __init__(self, jet_feat_dim: int, evt_feat_dim: int, cfg: ModelConfig) -> None:
        super().__init__()
        self.embedder = PerEventEmbedder(jet_feat_dim, evt_feat_dim, cfg)
        self.head = nn.Linear(cfg.embed_dim, 1)
        self.featurizer: FeatureStats | None = None  # set by ``train_nominal_classifier``

    def forward(self, jet_feats: torch.Tensor, jet_mask: torch.Tensor, evt_feats: torch.Tensor) -> torch.Tensor:
        return self.head(self.embedder(jet_feats, jet_mask, evt_feats)).squeeze(-1)

    @torch.no_grad()
    def score_arrays(
        self,
        jet_feats: np.ndarray,
        jet_mask: np.ndarray,
        evt_feats: np.ndarray,
        device: torch.device,
        batch_size: int = 2048,
    ) -> np.ndarray:
        """Logits ln(p_s/p_b) for numpy event arrays (no grad, batched); returns shape (n,) float32."""
        self.eval()
        n = jet_feats.shape[0]
        if n == 0:
            return np.empty(0, dtype=np.float32)
        out = np.empty(n, dtype=np.float32)
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            jf = torch.from_numpy(jet_feats[s:e]).to(device)
            jm = torch.from_numpy(jet_mask[s:e]).to(device)
            ef = torch.from_numpy(evt_feats[s:e]).to(device)
            out[s:e] = self(jf, jm, ef).cpu().numpy()
        return out

    def score_pool(self, pool: SplitProcessPool, device: torch.device) -> np.ndarray:
        """Logits for every event of ``pool``, featurised with the classifier's own featurizer."""
        if self.featurizer is None:
            return self.score_arrays(pool.jet_features, pool.jet_mask, pool.evt_features, device)
        return self.score_arrays(*self.featurizer.pool_inputs(pool), device)

    def score_events(self, events: EventBatch, device: torch.device) -> np.ndarray:
        """Logits for raw events (e.g. JES/TES-shifted), featurised with the classifier's own featurizer."""
        if self.featurizer is None:
            raise ValueError("classifier has no featurizer")
        return self.score_arrays(*self.featurizer(events), device)


def train_nominal_classifier(
    train_split: SplitDataset,
    val_split: SplitDataset,
    cfg: ModelConfig,
    device: torch.device,
    hh_k_factor: float = 1.0,
    epochs: int = 12,
    batches_per_epoch: int = 100,
    batch_size: int = 512,
    lr: float = 5e-4,
    seed: int = 123,
    patience: int = 15,
    max_seconds: float | None = None,
    augment: bool = False,
    val_size: int = 4096,
) -> NominalClassifier:
    """Train a nominal 50-50 HH (kl=1) vs background classifier at nominal nuisances.

    Events come from ``EventSource`` (``augment``: exact phi-rotation / eta-flip of training events);
    the returned model carries the training split's featurizer (``score_pool`` / ``score_events``).

    Each batch is half signal, half background (background split by nominal yields), so the logit
    estimates ln(p_s/p_b). AdamW + cosine LR, early stopping on ``val_split`` BCE after ``patience``
    epochs without improvement, optional wall-clock cap ``max_seconds``. Returns the best-validation model
    (``model.train_info``: epochs run, best epoch, best validation BCE, optimiser steps, ``val_size``).
    ``val_size`` is the number of events of the fixed validation batch (default 4096, evaluated in chunks).
    """
    train_src = EventSource(train_split, augment=augment, hh_k_factor=hh_k_factor)
    val_src = EventSource(val_split, featurizer=train_src.featurizer, hh_k_factor=hh_k_factor)

    model = NominalClassifier(jet_feat_dim=train_src.jet_dim, evt_feat_dim=train_src.evt_dim, cfg=cfg).to(device)
    model.featurizer = train_src.featurizer
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    rng = np.random.default_rng(seed)

    def sample_50_50(src: EventSource, bs: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        half = bs // 2
        bkg_y = np.array([src.weights(b).sum() for b in src.backgrounds], dtype=np.float64)
        bkg_counts = rng.multinomial(bs - half, bkg_y / max(bkg_y.sum(), 1e-12))
        parts = [src.draw(src.signal, half, rng, kl=1.0)[:3]]
        parts += [src.draw(b, int(nb), rng)[:3] for b, nb in zip(src.backgrounds, bkg_counts) if nb > 0]
        jf, jm, ef = (torch.from_numpy(np.concatenate([p[i] for p in parts], axis=0)) for i in range(3))
        y = torch.cat([torch.ones(half), torch.zeros(bs - half)], dim=0)
        return jf, jm, ef, y

    val_batch = sample_50_50(val_src, val_size)
    best_epoch = 0
    epochs_run = 0
    best_val = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs * batches_per_epoch, 1), eta_min=1e-5)
    t_start = time.time()
    no_improve = 0

    for ep in range(epochs):
        model.train()
        for _ in range(batches_per_epoch):
            jf, jm, ef, y = [t.to(device) for t in sample_50_50(train_src, batch_size)]
            loss = F.binary_cross_entropy_with_logits(model(jf, jm, ef), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            vloss = 0.0
            nv = int(val_batch[3].shape[0])
            for s0 in range(0, nv, 4096):
                jf_v, jm_v, ef_v, y_v = [t[s0 : s0 + 4096].to(device) for t in val_batch]
                vloss += float(F.binary_cross_entropy_with_logits(model(jf_v, jm_v, ef_v), y_v, reduction="sum").item())
            vloss /= nv
        epochs_run = ep + 1
        if vloss < best_val - 1e-5:
            best_val = vloss
            best_epoch = ep + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= patience:
            break
        if max_seconds is not None and (time.time() - t_start) >= max_seconds:
            break

    model.load_state_dict(best_state)
    model.train_info = {"epochs_run": epochs_run, "best_epoch": best_epoch, "best_val_bce": best_val,
                        "steps": epochs_run * batches_per_epoch, "val_size": val_size, "batch_size": batch_size}
    return model


def get_nominal_scorer(
    reference: "Path | str | None",
    train_split: SplitDataset,
    val_split: SplitDataset,
    cfg: ModelConfig,
    device: torch.device,
    hh_k_factor: float = 1.0,
    log=print,
    **train_kwargs,
):
    """Return ``(scorer, info)``: a pretrained reference ensemble scorer, or a freshly trained legacy classifier.

    With ``reference`` (path to a ``ReferenceRatioEnsemble`` file) the ensemble is loaded on ``device`` and
    ``ens.scorer(kl=1.0)`` is returned (no training). Otherwise ``train_nominal_classifier`` is run with
    ``train_kwargs``. Either object exposes ``score_pool(pool, device)`` and ``score_events(events, device)``
    (featurising with its own featurizer; use these rather than ``score_arrays`` on pool arrays) returning
    ln p_s/p_b at the SM. ``info`` is a JSON-serialisable record of the choice.
    """
    t0 = time.time()
    if reference is not None:
        from .reference_ratio import ReferenceRatioEnsemble

        ens = ReferenceRatioEnsemble.load(Path(reference), device)
        scorer = ens.scorer(kl=1.0)
        log(f"[clf] using pretrained reference ensemble {reference} (loaded in {time.time() - t0:.1f}s; no training)")
        return scorer, {"classifier": "reference_ratio", "reference": str(reference)}
    clf = train_nominal_classifier(train_split, val_split, cfg, device, hh_k_factor=hh_k_factor, **train_kwargs)
    log(f"[clf] legacy NominalClassifier trained in {time.time() - t0:.0f}s")
    return clf, {"classifier": "legacy_nominal", "reference": None}


class NominalClassifierImportanceSampler:
    """Importance sampler using a trained NominalClassifier surrogate (sigmoid(logit) scores)."""

    def __init__(self, classifier: NominalClassifier, device: torch.device) -> None:
        self.classifier = classifier
        self.device = device

    @classmethod
    def fit(
        cls,
        train_split: SplitDataset,
        val_split: SplitDataset,
        cfg: ModelConfig,
        device: torch.device,
        hh_k_factor: float = 1.0,
        epochs: int = 30,
        batches_per_epoch: int = 150,
        batch_size: int = 512,
        patience: int = 10,
        max_seconds: float | None = 180.0,
        seed: int = 123,
        augment: bool = False,
    ) -> "NominalClassifierImportanceSampler":
        """Train a ``NominalClassifier`` (wall-clock capped at ``max_seconds``) and wrap it."""
        clf = train_nominal_classifier(
            train_split=train_split,
            val_split=val_split,
            cfg=cfg,
            device=device,
            hh_k_factor=hh_k_factor,
            epochs=epochs,
            batches_per_epoch=batches_per_epoch,
            batch_size=batch_size,
            patience=patience,
            max_seconds=max_seconds,
            seed=seed,
            augment=augment,
        )
        return cls(clf, device)

    def score_split(self, split: SplitDataset) -> dict[str, np.ndarray]:
        """Per-process, per-event signal-likeness s(x) = sigmoid(logit) in (0, 1) for every pool in ``split``."""
        scores: dict[str, np.ndarray] = {}
        for pname, pool in split.processes.items():
            logits = self.classifier.score_pool(pool, self.device).astype(np.float64)
            probs = np.where(logits >= 0.0, 1.0 / (1.0 + np.exp(-logits)), np.exp(logits) / (1.0 + np.exp(logits)))
            scores[pname] = probs
        return scores


class BinnedClassifierNuisanceModel:
    """1D binned Poisson likelihood over ln(1 + s/b) of a ``NominalClassifier`` score, with nuisance marginalisation.

    Bins: ``n_bins`` equal-width bins in the transformed score between 0 and the 98th percentile of
    signal scores (open-ended first/last bins), then merged from the highest score downward until
    each bin holds at least ``min_sb_per_bin`` expected signal+background events and its nominal
    background template has a relative MC statistical uncertainty sqrt(sum w^2)/sum w of at most
    ``max_bkg_mc_rel_err`` (None disables the MC-stat requirement). Templates (HH at
    kl = 1, 0, 2, plus background, and their sum-of-squared-weights) are built from ``n_nuis_samples``
    nuisance draws from ``nuisance_model`` (shape nuisances re-score the shifted events), and
    ``log_likelihood_grid`` marginalises over them.
    """

    def __init__(
        self,
        classifier: NominalClassifier,
        template_sampler: ProcessSampler,
        feature_stats: FeatureStats,
        nuisance_model: NuisanceModel,
        device: torch.device,
        n_bins: int = 25,
        min_sb_per_bin: float = 0.5,
        n_nuis_samples: int = 64,
        max_bkg_mc_rel_err: float | None = 0.2,
        seed: int = 42,
        eps: float = 1e-6,
    ) -> None:
        self.classifier = classifier
        self.feature_stats = feature_stats
        self.nuisance_model = nuisance_model
        self.device = device
        self.eps = eps

        s_tot = max(float(template_sampler.hh_weights[:, 0].sum()), 1e-12)
        b_tot = max(float(sum(template_sampler.bkg_yields.values())), 1e-12)
        self.s_over_b_norm = s_tot / b_tot

        split = template_sampler.split
        sig_pool = split.processes[template_sampler.signal]
        sig_scores = self.transform_scores(classifier.score_pool(sig_pool, device))
        nom_bkg_scores = {
            b: self.transform_scores(classifier.score_pool(split.processes[b], device))
            for b in template_sampler.backgrounds
        }

        u_hi = float(np.quantile(sig_scores, 0.98)) if len(sig_scores) > 0 else 1.0
        if u_hi <= 1e-12:
            u_hi = max(float(sig_scores.max()), 1e-3) if len(sig_scores) > 0 else 1.0
        fine_edges = np.linspace(0.0, u_hi, max(int(n_bins), 2) + 1, dtype=np.float64)
        fine_edges[0] = -np.inf
        fine_edges[-1] = np.inf
        fine_sb = np.histogram(sig_scores, bins=fine_edges, weights=template_sampler.hh_weights[:, 0])[0] + sum(
            np.histogram(nom_bkg_scores[b], bins=fine_edges, weights=split.processes[b].weights[:, 0])[0]
            for b in template_sampler.backgrounds
        )
        fine_b = sum(
            np.histogram(nom_bkg_scores[b], bins=fine_edges, weights=split.processes[b].weights[:, 0])[0]
            for b in template_sampler.backgrounds
        )
        fine_b2 = sum(
            np.histogram(nom_bkg_scores[b], bins=fine_edges, weights=split.processes[b].weights[:, 0] ** 2)[0]
            for b in template_sampler.backgrounds
        )
        # Merge from highest ln(1+s/b) bin downward so every bin has >= min_sb_per_bin expected events
        # and enough background MC to support it (relative MC error of the background <= max_bkg_mc_rel_err).
        merged_edges = [np.inf]
        acc_sb = acc_b = acc_b2 = 0.0
        for i in range(len(fine_sb) - 1, 0, -1):
            acc_sb += float(fine_sb[i])
            acc_b += float(fine_b[i])
            acc_b2 += float(fine_b2[i])
            mc_ok = max_bkg_mc_rel_err is None or (acc_b > 0 and np.sqrt(acc_b2) <= max_bkg_mc_rel_err * acc_b)
            if acc_sb >= min_sb_per_bin and mc_ok:
                merged_edges.append(float(fine_edges[i]))
                acc_sb = acc_b = acc_b2 = 0.0
        merged_edges.append(-np.inf)
        self.bin_edges = np.unique(np.array(merged_edges[::-1], dtype=np.float64))
        self.n_bins = len(self.bin_edges) - 1

        rng = np.random.default_rng(seed)
        psi_batch = nuisance_model.sample_prior(n_nuis_samples, rng)
        has_shape = nuisance_model.has_shape_nuisances()

        # Precompute nominal templates once if shape nuisances are inactive
        nom_bkg = {
            b: np.histogram(nom_bkg_scores[b], bins=self.bin_edges, weights=split.processes[b].weights[:, 0])[0]
            for b in template_sampler.backgrounds
        }
        nom_hh = np.stack(
            [
                np.histogram(sig_scores, bins=self.bin_edges, weights=template_sampler.hh_weights[:, c])[0]
                for c in range(3)
            ],
            axis=0,
        )

        self.bkg_templates = np.zeros((n_nuis_samples, self.n_bins), dtype=np.float64)
        self.bkg_w2_templates = np.zeros((n_nuis_samples, self.n_bins), dtype=np.float64)
        self.hh_templates = np.zeros((n_nuis_samples, 3, self.n_bins), dtype=np.float64)
        self.hh_w2_templates = np.zeros((n_nuis_samples, 3, 3, self.n_bins), dtype=np.float64)

        nom_bkg_w2 = {
            b: np.histogram(
                nom_bkg_scores[b],
                bins=self.bin_edges,
                weights=split.processes[b].weights[:, 0] ** 2,
            )[0]
            for b in template_sampler.backgrounds
        }
        nom_hh_w2 = np.zeros((3, 3, self.n_bins), dtype=np.float64)
        for a in range(3):
            for c in range(a, 3):
                h_ac = np.histogram(
                    sig_scores,
                    bins=self.bin_edges,
                    weights=template_sampler.hh_weights[:, a] * template_sampler.hh_weights[:, c],
                )[0]
                nom_hh_w2[a, c] = h_ac
                nom_hh_w2[c, a] = h_ac

        for r in range(n_nuis_samples):
            psi_r = psi_batch.slice(r)
            if has_shape:
                jes = float(psi_r.get("jes_scale", 1.0))
                tes = float(psi_r.get("tes_scale", 1.0))
                jer = float(psi_r.get("jer_scale", 0.0))
                for b in template_sampler.backgrounds:
                    pool = split.processes[b]
                    shifted, pass_w = pool.events().shifted(jes, tes, jer, rng=rng)
                    sc = self.transform_scores(classifier.score_events(shifted, device))
                    w = pool.weights[:, 0] * pass_w * nuisance_model.process_rate_multiplier(b, psi_r)
                    self.bkg_templates[r] += np.histogram(sc, bins=self.bin_edges, weights=w)[0]
                    self.bkg_w2_templates[r] += np.histogram(sc, bins=self.bin_edges, weights=w**2)[0]
                shifted_s, pass_ws = sig_pool.events().shifted(jes, tes, jer, rng=rng)
                sc_s = self.transform_scores(classifier.score_events(shifted_s, device))
                s_mult = nuisance_model.process_rate_multiplier(template_sampler.signal, psi_r)
                w_sig = template_sampler.hh_weights * (pass_ws * s_mult)[:, None]
                for c in range(3):
                    self.hh_templates[r, c] = np.histogram(sc_s, bins=self.bin_edges, weights=w_sig[:, c])[0]
                for a in range(3):
                    for c in range(a, 3):
                        h_ac = np.histogram(sc_s, bins=self.bin_edges, weights=w_sig[:, a] * w_sig[:, c])[0]
                        self.hh_w2_templates[r, a, c] = h_ac
                        self.hh_w2_templates[r, c, a] = h_ac
            else:
                for b in template_sampler.backgrounds:
                    mult = nuisance_model.process_rate_multiplier(b, psi_r)
                    self.bkg_templates[r] += nom_bkg[b] * mult
                    self.bkg_w2_templates[r] += nom_bkg_w2[b] * (mult**2)
                s_mult = nuisance_model.process_rate_multiplier(template_sampler.signal, psi_r)
                self.hh_templates[r] = nom_hh * s_mult
                self.hh_w2_templates[r] = nom_hh_w2 * (s_mult**2)

    def transform_scores(self, logits: np.ndarray) -> np.ndarray:
        """Map raw 50-50 classifier logits ln(p_s/p_b) to ln(1 + (S_tot/B_tot) * exp(logit))."""
        z = np.clip(np.asarray(logits, dtype=np.float64), -30.0, 30.0)
        return np.log1p(self.s_over_b_norm * np.exp(z))

    def log_likelihood_grid(
        self,
        observed_counts: np.ndarray,
        mu_grid: np.ndarray,
        kl_grid: np.ndarray,
        include_mc_stat: bool = True,
    ) -> np.ndarray:
        """Nuisance-marginalised binned log-likelihood on the (mu, kl) grid.

        Args:
            observed_counts: (n_sets, n_bins) histograms of transformed scores.
            include_mc_stat: if True use the moment-matched Gamma-Poisson MC-stat likelihood,
                else plain Poisson.

        Returns an array of shape (n_sets, n_mu, n_kl).
        """
        obs = np.asarray(observed_counts, dtype=np.float64)  # (N_sets, B)
        c_nom, c_kl0, c_kl2 = hh_reweight_coefficients(kl_grid)  # (n_kl,)
        c_mat = np.stack([c_nom, c_kl0, c_kl2], axis=-1)  # (n_kl, 3)
        # (R, n_kl, B)
        hh_kl = (
            c_nom[None, :, None] * self.hh_templates[:, 0:1, :]
            + c_kl0[None, :, None] * self.hh_templates[:, 1:2, :]
            + c_kl2[None, :, None] * self.hh_templates[:, 2:3, :]
        )
        # (R, n_mu, n_kl, B)
        lam = np.maximum(
            self.bkg_templates[:, None, None, :] + mu_grid[None, :, None, None] * hh_kl[:, None, :, :],
            self.eps,
        )
        const = gammaln(obs + 1.0).sum(axis=-1)  # (N_sets,)
        if not include_mc_stat:
            log_lam = np.log(lam)
            sum_lam = lam.sum(axis=-1)  # (R, n_mu, n_kl)
            n_log_lam = np.einsum("sb,rmkb->srmk", obs, log_lam)
            ll_per_psi = n_log_lam - sum_lam[None, :, :, :] - const[:, None, None, None]
            return logsumexp(ll_per_psi, axis=1) - math.log(self.bkg_templates.shape[0])

        # Moment-matched Gamma-Poisson (Negative Binomial) marginalization over finite-MC template variance
        # (Gamma shape/rate matched to the template mean and MC variance; not an exact marginalization)
        hh_w2_kl = np.einsum("ka,kc,racb->rkb", c_mat, c_mat, self.hh_w2_templates)  # (R, n_kl, B)
        var_mc = np.maximum(
            self.bkg_w2_templates[:, None, None, :] + (mu_grid[None, :, None, None] ** 2) * hh_w2_kl[:, None, :, :],
            0.0,
        )
        use_nb = var_mc > (1e-8 * (lam**2))
        alpha = np.where(use_nb, (lam**2) / np.maximum(var_mc, 1e-18), 1e8)
        beta = np.where(use_nb, lam / np.maximum(var_mc, 1e-18), 1e8 / np.maximum(lam, self.eps))
        # Broadcast to (N_sets, R, n_mu, n_kl, B)
        obs_b = obs[:, None, None, None, :]
        a_b = alpha[None, :, :, :, :]
        b_b = beta[None, :, :, :, :]
        nb_ll = (
            gammaln(obs_b + a_b)
            - gammaln(a_b)
            + a_b * (np.log(b_b) - np.log1p(b_b))
            - obs_b * np.log1p(b_b)
        )
        pois_ll = obs_b * np.log(lam[None, :, :, :, :]) - lam[None, :, :, :, :]
        bin_ll = np.where(use_nb[None, :, :, :, :], nb_ll, pois_ll)
        ll_per_psi = bin_ll.sum(axis=-1) - const[:, None, None, None]
        return logsumexp(ll_per_psi, axis=1) - math.log(self.bkg_templates.shape[0])
