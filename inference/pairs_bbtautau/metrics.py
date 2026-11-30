"""Evaluation metrics for posteriors over theta = (mu_HH, kappa_lambda).

* ``evaluate_stage3_model``: test NLL (physical units; the uniform-prior baseline is
  ``prior.prior_nll``), MAE and range-normalised MAE (RMAE = MAE / prior width) of the posterior mean,
  and calibration via ACAUC -- the area between the empirical coverage curve and the diagonal
  (0 = perfectly calibrated), for the 2D HPD region and for each central 1D marginal interval.
  Returns an ``EvaluationResults``.
* ``compute_empirical_coverage_1d`` / ``compute_empirical_coverage_2d_hpd``: the coverage + ACAUC
  building blocks (also used for the grid-based baselines in ``benchmarks.py``).
* ``compute_mu_upper_limits_and_q0`` / ``calibrate_discovery_significance``: Bayesian 95 percent upper
  limits on mu and the discovery statistic q0 = 2 (ln p_max - ln p(mu=0)) from a 1D log p(mu | X) on a
  grid, and its empirical calibration against background-only (mu = 0) toys, which removes the
  mu >= 0 boundary bias of the raw Z0 = sqrt(q0). Used by ``run_binned_classifier.py``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .models import PairsModel
from .physics import UniformPrior2D


@dataclass
class EvaluationResults:
    """Summary metrics and per-test-dataset predictions.

    Scalars: ``test_nll`` (physical units, mean over test sets), ``prior_nll`` (uniform-prior baseline),
    MAE / RMAE per parameter (``rmae_mean`` is their average), and the three ACAUC values.
    Arrays: ``alpha_grid`` and the matching empirical coverage curves ``cov_*``; per-set
    ``theta_true`` (n, 2), posterior ``theta_mean`` / ``theta_std`` (n, 2) and ``n_events`` (n,).
    """

    test_nll: float
    prior_nll: float
    mae_mu: float
    mae_kl: float
    rmae_mu: float
    rmae_kl: float
    rmae_mean: float
    acauc_2d_hpd: float
    acauc_mu_marginal: float
    acauc_kl_marginal: float
    alpha_grid: np.ndarray
    cov_2d_hpd: np.ndarray
    cov_mu_marginal: np.ndarray
    cov_kl_marginal: np.ndarray
    theta_true: np.ndarray
    theta_mean: np.ndarray
    theta_std: np.ndarray
    n_events: np.ndarray


def compute_empirical_coverage_1d(
    samples_1d: np.ndarray,
    true_1d: np.ndarray,
    alpha_grid: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Compute central credible interval coverage curve and ACAUC for a 1D marginal.

    Args:
        samples_1d: Posterior samples of shape (n_test, n_samples).
        true_1d: Ground truth values of shape (n_test,).
        alpha_grid: Credible levels in [0, 1].
    """
    pit = np.mean(samples_1d <= true_1d[:, None], axis=1)
    # Minimal central interval level containing the truth: |2 * pit - 1|
    u_central = np.abs(2.0 * pit - 1.0)
    coverage = np.mean(u_central[:, None] <= alpha_grid[None, :], axis=0)
    acauc = float(np.trapezoid(np.abs(coverage - alpha_grid), alpha_grid))
    return coverage, acauc


def compute_empirical_coverage_2d_hpd(
    sample_log_probs: np.ndarray,
    true_log_probs: np.ndarray,
    alpha_grid: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Compute 2D Highest Posterior Density (HPD) credible region coverage and ACAUC.

    For each test example j, u_j = P_{theta ~ q}[log q(theta|X_j) >= log q(theta_true|X_j)]
    is the smallest HPD credible level containing theta_true.
    """
    u_hpd = np.mean(sample_log_probs >= true_log_probs[:, None], axis=1)
    coverage = np.mean(u_hpd[:, None] <= alpha_grid[None, :], axis=0)
    acauc = float(np.trapezoid(np.abs(coverage - alpha_grid), alpha_grid))
    return coverage, acauc


@torch.no_grad()
def evaluate_stage3_model(
    model: PairsModel,
    prior: UniformPrior2D,
    agg_test: dict[str, np.ndarray],
    device: torch.device,
    num_samples: int = 1000,
    num_acauc_levels: int = 100,
    batch_size: int = 256,
) -> EvaluationResults:
    """Evaluate a trained PAIRS model on cached test aggregates.

    Args:
        agg_test: dict with ``theta`` (n, 2), ``T_bar`` (n, l) and ``N`` (n,) as produced by Stage 2.
        num_samples: posterior samples per set, used for the posterior mean/std, MAE and coverage
            (the NLL is exact, not sample based).
        num_acauc_levels: points on the credible-level grid in [0, 1].
    """
    model.eval()
    thetas = torch.from_numpy(agg_test["theta"]).float()
    t_bars = torch.from_numpy(agg_test["T_bar"]).float()
    counts = torch.from_numpy(agg_test["N"]).long()
    n_test = int(thetas.shape[0])

    all_nll = []
    all_samples = []
    all_sample_logp = []

    for start in range(0, n_test, batch_size):
        end = min(start + batch_size, n_test)
        th_b = thetas[start:end].to(device)
        tb_b = t_bars[start:end].to(device)
        n_b = counts[start:end].to(device)

        # log_prob_* is the target posterior up to a per-set constant when the head was trained under a
        # tilted prior; log_z (0 otherwise) normalises it.
        samples_b, log_z = model.sample_from_aggregates(tb_b, n_b, num_samples=num_samples, return_log_z=True)
        logp_true = model.log_prob_from_aggregates(th_b, tb_b, n_b) - log_z
        nll_b = -logp_true

        # Evaluate log_prob of drawn samples for exact 2D HPD ACAUC
        cond = model.build_context(tb_b, n_b)
        cond_rep = cond.unsqueeze(1).expand(-1, num_samples, -1)
        sample_logp_b = model.log_prob_theta(samples_b, cond_rep) - log_z[:, None]

        all_nll.append(nll_b.cpu().numpy())
        all_samples.append(samples_b.cpu().numpy())
        all_sample_logp.append(sample_logp_b.cpu().numpy())

    nll_arr = np.concatenate(all_nll, axis=0)
    samples_arr = np.concatenate(all_samples, axis=0)  # (n_test, num_samples, 2)
    sample_logp_arr = np.concatenate(all_sample_logp, axis=0)
    true_logp_arr = -nll_arr

    theta_true = agg_test["theta"]
    theta_mean = samples_arr.mean(axis=1)
    theta_std = samples_arr.std(axis=1)

    abs_err = np.abs(theta_mean - theta_true)
    mae_mu = float(abs_err[:, 0].mean())
    mae_kl = float(abs_err[:, 1].mean())
    r_mu, r_kl = prior.cfg.ranges
    rmae_mu = mae_mu / float(r_mu)
    rmae_kl = mae_kl / float(r_kl)
    rmae_mean = 0.5 * (rmae_mu + rmae_kl)

    alpha_grid = np.linspace(0.0, 1.0, num_acauc_levels)
    cov_2d, acauc_2d = compute_empirical_coverage_2d_hpd(sample_logp_arr, true_logp_arr, alpha_grid)
    cov_mu, acauc_mu = compute_empirical_coverage_1d(samples_arr[:, :, 0], theta_true[:, 0], alpha_grid)
    cov_kl, acauc_kl = compute_empirical_coverage_1d(samples_arr[:, :, 1], theta_true[:, 1], alpha_grid)

    return EvaluationResults(
        test_nll=float(nll_arr.mean()),
        prior_nll=float(prior.prior_nll),
        mae_mu=mae_mu,
        mae_kl=mae_kl,
        rmae_mu=rmae_mu,
        rmae_kl=rmae_kl,
        rmae_mean=rmae_mean,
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
        n_events=agg_test["N"],
    )


def compute_mu_upper_limits_and_q0(
    logp_mu: np.ndarray,
    mu_grid: np.ndarray,
    cred_level: float = 0.95,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Bayesian upper limits and raw discovery statistic q0 from 1D log p(mu | data).

    Args:
        logp_mu: Unnormalized log-posterior/likelihood values of shape (n_sets, n_mu)
            evaluated on a uniform mu_grid starting at mu = 0.
        mu_grid: 1D array of signal strength grid points of shape (n_mu,), starting at 0.
        cred_level: Posterior credible level for the upper limit (default 0.95).

    Returns:
        (upper_limits, q0, z0_raw), each of shape (n_sets,), with
        q0 = max(2 (max_mu ln p - ln p(mu=0)), 0) and z0_raw = sqrt(q0).
    """
    lp = np.asarray(logp_mu, dtype=np.float64)
    grid = np.asarray(mu_grid, dtype=np.float64)
    if lp.ndim != 2 or grid.ndim != 1 or lp.shape[1] != grid.shape[0]:
        raise ValueError(f"Shape mismatch: logp_mu {lp.shape} vs mu_grid {grid.shape}")
    if grid.shape[0] < 2:
        raise ValueError("mu_grid must contain at least 2 points")

    q0 = np.maximum(2.0 * (lp.max(axis=1) - lp[:, 0]), 0.0)
    z0_raw = np.sqrt(q0)

    lp_norm = lp - lp.max(axis=1, keepdims=True)
    cdf = np.cumsum(np.exp(lp_norm), axis=1)
    cdf /= cdf[:, -1:]
    upper_limits = np.array([np.interp(cred_level, cdf[i], grid) for i in range(lp.shape[0])], dtype=np.float64)
    return upper_limits, q0, z0_raw


def calibrate_discovery_significance(
    q0_obs: np.ndarray,
    q0_null: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Calibrate discovery significance Z0 empirically against a background-only (mu=0) null ensemble.

    Uses the conservative empirical p-value p0 = (1 + #{q0_null >= q0_obs}) / (1 + N_null)
    and maps to Gaussian significance Z0_cal = Phi^{-1}(1 - p0).

    Args:
        q0_obs: Observed discovery test statistics of shape (n_obs,).
        q0_null: Null (mu=0) discovery test statistics of shape (n_null,).

    Returns:
        (p0, z0_cal), each of shape (n_obs,).
    """
    obs = np.asarray(q0_obs, dtype=np.float64)
    null_sorted = np.sort(np.asarray(q0_null, dtype=np.float64))
    n_null = null_sorted.shape[0]
    if n_null == 0:
        raise ValueError("q0_null must be non-empty")

    # Number of null toys with q0_null >= obs
    idx_first_ge = np.searchsorted(null_sorted, obs, side="left")
    n_ge = n_null - idx_first_ge
    p0 = np.minimum((1.0 + n_ge) / (1.0 + float(n_null)), 1.0 - 0.5 / (1.0 + float(n_null)))
    z0_cal = torch.erfinv(torch.tensor(1.0 - 2.0 * p0, dtype=torch.float64)).numpy() * np.sqrt(2.0)
    return p0, z0_cal

