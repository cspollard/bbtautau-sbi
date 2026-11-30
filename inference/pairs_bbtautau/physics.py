"""Physics model: HH kappa_lambda reweighting, prior, nuisances and pseudo-experiment samplers.

* kappa_lambda dependence: the HH weight is exactly quadratic in kl, so every event stores weights
  at kl = 1, 0, 2 (columns "nom", "kl0", "kl2") and ``hh_reweight_coefficients`` /
  ``compute_hh_weights`` evaluate w(mu_HH, kl) = mu * sum_j c_j(kl) w_j (``--k-factor`` is applied by the
  samplers).
* ``UniformPrior2D``: uniform prior on (mu_HH, kl) with standardisation helpers and the
  uniform-prior baseline NLL ``prior_nll = log(range_mu * range_kl)``.
* Nuisances (``NuisanceModel`` interface): ``StatOnlyNuisanceModel`` (none),
  ``LogNormalNormNuisanceModel`` (log-normal rate multipliers per process, psi = exp(sigma z)) and
  ``CombinedNormAndShapeNuisanceModel`` (adds JES / TES scale factors and a JER smearing width,
  applied to raw jet momenta by ``apply_shape_nuisance_to_raw_jets``). ``build_nuisance_model``
  maps a ``NuisanceConfig`` to the right class.
* ``ProcessSampler``: draws events from one split. Stage 1 small sets (N in {1, M}) either from the
  per-theta mixture (``sample_small_sets_batch``) or from a fixed 50/50 bkg/HH proposal with exact
  importance weights (``sample_small_sets_importance_weighted``; handles signed weights, nuisances
  and optional per-event importance scores from an ``EventImportanceSampler``, which use a
  defensive mixture q = p/2 + q_score/2 with q_score proportional to p * score).
* ``VectorizedAggregateSampler``: Stage 2 / Stage 3 pseudo-datasets. Per set it draws Poisson
  multiplicities for every MC event (optionally with Poisson(1) MC-weight bootstrap) and returns the mean
  of the selected events' cached embeddings, T_bar, together with N and N_hh.

Event arrays live in ``data.SplitDataset``; all weights are in expected events at the configured luminosity.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np
import torch

from .config import NuisanceConfig, PriorConfig
from .data import FeatureStats, SplitDataset, featurize_raw_jets


def hh_reweight_coefficients(kappa_lambda: np.ndarray | float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quadratic Lagrange coefficients (c_nom [kl=1], c_kl0 [kl=0], c_kl2 [kl=2]) at ``kappa_lambda``.

    They satisfy c_nom + c_kl0 + c_kl2 = 1 and reproduce the three input points exactly.
    """
    kl = np.asarray(kappa_lambda, dtype=np.float64)
    c_kl0 = 0.5 * (kl - 1.0) * (kl - 2.0)
    c_nom = kl * (2.0 - kl)
    c_kl2 = 0.5 * kl * (kl - 1.0)
    return c_nom, c_kl0, c_kl2


def compute_hh_weights(
    weights_3col: np.ndarray,
    mu_hh: np.ndarray | float,
    kappa_lambda: np.ndarray | float,
    clamp_negative: bool = True,
) -> np.ndarray:
    """Compute exact quadratic HH event weights w_i(mu_HH, kappa_lambda).

    Args:
        weights_3col: Array of shape (..., 3) with columns [weight_nom, weight_kl0, weight_kl2].
        mu_hh: Signal strength multiplier(s), broadcastable against weights_3col[..., 0].
        kappa_lambda: Higgs trilinear coupling modifier(s).
        clamp_negative: Clamp tiny numerical negative values to 0.0 if any arise.
    """
    w = np.asarray(weights_3col, dtype=np.float64)
    mu = np.asarray(mu_hh, dtype=np.float64)
    c_nom, c_kl0, c_kl2 = hh_reweight_coefficients(kappa_lambda)
    combined = mu * (
        w[..., 0] * c_nom
        + w[..., 1] * c_kl0
        + w[..., 2] * c_kl2
    )
    if clamp_negative:
        combined = np.maximum(combined, 0.0)
    return combined


class UniformPrior2D:
    """Uniform 2D prior over theta = (mu_HH, kappa_lambda) with standardization helpers.

    Attributes: ``low``/``high``/``ranges`` (2,), ``mean`` and ``std`` (= range / sqrt(12)) used to
    standardise the flow targets, ``prior_nll`` = log(range_mu * range_kl) (the NLL of the prior itself).
    """

    def __init__(self, cfg: PriorConfig) -> None:
        cfg.validate()
        self.cfg = cfg
        self.low = np.array([cfg.mu_min, cfg.kl_min], dtype=np.float64)
        self.high = np.array([cfg.mu_max, cfg.kl_max], dtype=np.float64)
        self.ranges = self.high - self.low
        self.mean = 0.5 * (self.low + self.high)
        self.std = self.ranges / np.sqrt(12.0)
        self.log_std_sum = float(np.sum(np.log(self.std)))
        self.prior_nll = float(np.sum(np.log(self.ranges)))

    def sample(
        self,
        n: int,
        rng: np.random.Generator,
        mu_max_override: float | None = None,
    ) -> np.ndarray:
        """Draw n samples of (mu_HH, kappa_lambda) in physical units, shape (n, 2) float32.

        ``mu_max_override`` replaces the upper mu bound (used for widened Stage 1 / NRE-oracle ranges).
        """
        high = self.high.copy()
        if mu_max_override is not None:
            high[0] = float(mu_max_override)
        u = rng.uniform(0.0, 1.0, size=(n, 2))
        return (self.low + u * (high - self.low)).astype(np.float32)

    def standardize_np(self, theta: np.ndarray) -> np.ndarray:
        """(theta - mean) / std for theta of shape (..., 2)."""
        return ((theta.astype(np.float64) - self.mean) / self.std).astype(np.float32)

    def unstandardize_np(self, theta_std: np.ndarray) -> np.ndarray:
        """Inverse of ``standardize_np``."""
        return (theta_std.astype(np.float64) * self.std + self.mean).astype(np.float32)

    def in_bounds(self, theta: np.ndarray) -> np.ndarray:
        """Boolean mask, True where theta (..., 2) lies inside the prior box."""
        return np.all((theta >= self.low) & (theta <= self.high), axis=-1)


class TiltedMuPrior(UniformPrior2D):
    """Stage 3 training prior with extra mass at low mu_HH; kappa_lambda stays uniform.

    pi_train(mu) = (1 - f) / R + f * Exp(mu - mu_min; tau) truncated to [mu_min, mu_max], R = mu_max - mu_min.
    Training q(theta | x) under pi_train and multiplying by pi_target / pi_train (see
    ``mu_tilt_log_weight``) recovers the posterior under the uniform target prior, because
    the likelihood does not depend on the prior. The weight is bounded by 1 / (1 - f).
    Box, moments and ``prior_nll`` are those of the uniform target prior.
    """

    def __init__(self, cfg: PriorConfig, frac: float, scale: float) -> None:
        super().__init__(cfg)
        if not (0.0 < frac < 1.0) or scale <= 0.0:
            raise ValueError(f"TiltedMuPrior needs 0 < frac < 1 and scale > 0, got {frac}, {scale}")
        self.frac = float(frac)
        self.scale = float(scale)

    def sample(
        self,
        n: int,
        rng: np.random.Generator,
        mu_max_override: float | None = None,
    ) -> np.ndarray:
        if mu_max_override is not None:
            raise ValueError("TiltedMuPrior does not support mu_max_override")
        theta = super().sample(n, rng).astype(np.float64)
        lo, R = self.low[0], self.ranges[0]
        tilt = rng.uniform(size=n) < self.frac
        # inverse CDF of the exponential truncated to [0, R]
        u = rng.uniform(size=int(tilt.sum()))
        theta[tilt, 0] = lo - self.scale * np.log1p(-u * (1.0 - np.exp(-R / self.scale)))
        return theta.astype(np.float32)


def mu_tilt_log_weight(mu, mu_min: float, mu_max: float, frac: float, scale: float):
    """log pi_target(mu) - log pi_train(mu) for ``TiltedMuPrior`` (numpy array or torch tensor)."""
    R = mu_max - mu_min
    norm = scale * (1.0 - math.exp(-R / scale))
    if isinstance(mu, torch.Tensor):
        pi_tr = (1.0 - frac) / R + frac * torch.exp(-(mu - mu_min) / scale) / norm
        return -math.log(R) - torch.log(pi_tr)
    pi_tr = (1.0 - frac) / R + frac * np.exp(-(np.asarray(mu, dtype=np.float64) - mu_min) / scale) / norm
    return -math.log(R) - np.log(pi_tr)


@dataclass
class NuisanceSample:
    """Container for set-level nuisance parameters psi (empty in stat-only mode)."""

    values: dict[str, np.ndarray]

    def slice(self, idx: int) -> dict[str, float]:
        """The nuisance values of set ``idx`` as ``{name: float}``."""
        return {k: float(v[idx]) for k, v in self.values.items()}


class NuisanceModel(ABC):
    """Extensible interface for set-level nuisance parameters psi.

    New nuisances subclass this and plug into ``ProcessSampler`` / ``VectorizedAggregateSampler``
    without altering the PAIRS embedder, aggregator, or normalizing flow. psi is sampled per set
    from its prior; rate nuisances enter through ``process_rate_multiplier``, shape nuisances
    (``has_shape_nuisances() == True``) additionally need ``jes_scale`` / ``tes_scale`` /
    ``jer_scale`` entries.
    """

    @abstractmethod
    def sample_prior(self, n_sets: int, rng: np.random.Generator) -> NuisanceSample:
        """Sample n_sets independent nuisance realizations psi."""

    @abstractmethod
    def process_rate_multiplier(
        self,
        process_name: str,
        psi: dict[str, float] | None,
    ) -> float:
        """Return multiplicative rate scaling induced by psi for a given process."""

    def rate_multipliers(self, process_name: str, psi: NuisanceSample, n_sets: int) -> np.ndarray:
        """``process_rate_multiplier`` for every set of ``psi`` at once, shape (n_sets,) float64.

        Default: the per-set Python loop over ``psi.slice(i)`` (always correct); subclasses override with
        a vectorised version that returns bit-identical values.
        """
        return np.array(
            [self.process_rate_multiplier(process_name, psi.slice(i)) for i in range(n_sets)], dtype=np.float64
        )

    @abstractmethod
    def has_shape_nuisances(self) -> bool:
        """Return True if psi modifies per-event features or relative event weights."""


class StatOnlyNuisanceModel(NuisanceModel):
    """Stat-only inference (no active nuisance parameters)."""

    def sample_prior(self, n_sets: int, rng: np.random.Generator) -> NuisanceSample:
        return NuisanceSample(values={})

    def process_rate_multiplier(
        self,
        process_name: str,
        psi: dict[str, float] | None,
    ) -> float:
        return 1.0

    def rate_multipliers(self, process_name: str, psi: NuisanceSample, n_sets: int) -> np.ndarray:
        return np.ones(n_sets, dtype=np.float64)

    def has_shape_nuisances(self) -> bool:
        return False


class LogNormalNormNuisanceModel(NuisanceModel):
    """Log-normal normalization nuisances psi_p = exp(sigma_p * z_p), z_p ~ N(0, 1).

    ``log_sigmas`` maps process name -> sigma (``NuisanceConfig`` defaults: top/DYbb/ZH 0.5,
    higgs 0.2, HH 0.06). Processes not listed are not scaled.
    """

    def __init__(self, log_sigmas: dict[str, float]) -> None:
        self.log_sigmas = {str(k): float(v) for k, v in log_sigmas.items()}

    def sample_prior(self, n_sets: int, rng: np.random.Generator) -> NuisanceSample:
        values: dict[str, np.ndarray] = {}
        for pname, sigma in self.log_sigmas.items():
            if sigma > 0.0:
                z = rng.normal(0.0, 1.0, size=n_sets)
                values[pname] = np.exp(sigma * z).astype(np.float64)
            else:
                values[pname] = np.ones(n_sets, dtype=np.float64)
        return NuisanceSample(values=values)

    def process_rate_multiplier(
        self,
        process_name: str,
        psi: dict[str, float] | None,
    ) -> float:
        if psi is None or process_name not in psi:
            return 1.0
        return float(psi[process_name])

    def rate_multipliers(self, process_name: str, psi: NuisanceSample, n_sets: int) -> np.ndarray:
        if process_name not in psi.values:
            return np.ones(n_sets, dtype=np.float64)
        return np.asarray(psi.values[process_name], dtype=np.float64).reshape(n_sets)

    def has_shape_nuisances(self) -> bool:
        return False


def apply_shape_nuisance_to_raw_jets(
    raw_jets: np.ndarray,
    jet_mask: np.ndarray,
    jes_scale: np.ndarray | float,
    tes_scale: np.ndarray | float,
    jer_sigma: np.ndarray | float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Scale jet momenta: JES for non-tau jets, TES for tau jets, plus optional JER smearing.

    Args:
        raw_jets: (N, J, 6) columns (btag, ctag, tautag, px, py, pz); jet_mask: (N, J) bool.
        jes_scale, tes_scale: multiplicative scale per set (N,) or scalar.
        jer_sigma: Gaussian smearing width per set (N,) or scalar; applied only if ``rng`` is given
            (factor max(0, 1 + sigma * N(0, 1)) per jet).

    Returns a scaled copy of ``raw_jets``.
    """
    out = raw_jets.copy()
    is_b = jet_mask & (out[..., 0] == 1.0)
    is_tau = jet_mask & (out[..., 2] == 1.0) & (~is_b)

    jes = np.asarray(jes_scale, dtype=np.float32)
    tes = np.asarray(tes_scale, dtype=np.float32)
    if jes.ndim == 1:
        jes = jes[:, None]
    if tes.ndim == 1:
        tes = tes[:, None]

    scale = np.where(is_tau, tes, jes)
    jer = np.asarray(jer_sigma, dtype=np.float32)
    if rng is not None and np.any(jer > 0.0):
        if jer.ndim == 1:
            jer = jer[:, None]
        smear = np.maximum(0.0, 1.0 + jer * rng.normal(size=scale.shape).astype(np.float32))
        scale = scale * smear

    scale = scale * jet_mask.astype(np.float32)
    out[..., 3:6] = out[..., 3:6] * scale[..., None]
    return out


class CombinedNormAndShapeNuisanceModel(LogNormalNormNuisanceModel):
    """Log-normal rate nuisances plus JES/TES/JER shape nuisances.

    Extra psi entries per set: ``jes_scale = exp(jes_sigma z)``, ``tes_scale = exp(tes_sigma z)`` and
    ``jer_scale = jer_sigma |z|`` (the JER smearing width).
    """

    def __init__(
        self,
        log_sigmas: dict[str, float],
        jes_sigma: float = 0.03,
        tes_sigma: float = 0.03,
        jer_sigma: float = 0.05,
    ) -> None:
        super().__init__(log_sigmas)
        self.jes_sigma = float(jes_sigma)
        self.tes_sigma = float(tes_sigma)
        self.jer_sigma = float(jer_sigma)

    def sample_prior(self, n_sets: int, rng: np.random.Generator) -> NuisanceSample:
        sample = super().sample_prior(n_sets, rng)
        z_jes = rng.normal(0.0, 1.0, size=n_sets)
        z_tes = rng.normal(0.0, 1.0, size=n_sets)
        z_jer = rng.normal(0.0, 1.0, size=n_sets)
        sample.values["jes_scale"] = np.exp(self.jes_sigma * z_jes).astype(np.float64)
        sample.values["tes_scale"] = np.exp(self.tes_sigma * z_tes).astype(np.float64)
        sample.values["jer_scale"] = (self.jer_sigma * np.abs(z_jer)).astype(np.float64)
        return sample

    def has_shape_nuisances(self) -> bool:
        return True


def build_nuisance_model(cfg: NuisanceConfig) -> NuisanceModel:
    """Instantiate the ``NuisanceModel`` selected by ``cfg.mode`` (stat_only / norm / norm_shape)."""
    if cfg.mode == "stat_only":
        return StatOnlyNuisanceModel()
    if cfg.mode == "norm":
        return LogNormalNormNuisanceModel(cfg.log_sigmas)
    if cfg.mode == "norm_shape":
        return CombinedNormAndShapeNuisanceModel(
            cfg.log_sigmas,
            jes_sigma=cfg.jes_sigma,
            tes_sigma=cfg.tes_sigma,
            jer_sigma=cfg.jer_sigma,
        )
    raise ValueError(f"Unknown nuisance mode: {cfg.mode}")


@runtime_checkable
class EventImportanceSampler(Protocol):
    """User-pluggable per-event importance scorer for Stage 1 training.

    Implementations return a dict mapping each process name in ``split.processes``
    to a 1D non-negative array of per-event importance scores (one entry per event in the pool);
    ``ProcessSampler`` turns them into a defensive proposal q = p/2 + q_score/2 with
    q_score proportional to p * score and corrects with weights p / q. See
    ``benchmarks.NominalClassifierImportanceSampler`` and ../Importance.md.
    """

    def score_split(self, split: SplitDataset) -> dict[str, np.ndarray]:
        ...


class ProcessSampler:
    """Vectorized event sampler for a single split (train_s1, train_s3, val or test).

    Args:
        split: the event pools to sample from.
        nuisance_model: rate / shape nuisances (default: stat-only).
        hh_k_factor: multiplies the HH weights.
        feature_stats: required for shape nuisances (to re-featurise shifted jets).
        event_scores: optional per-event importance scores (see ``EventImportanceSampler``).

    Attributes of note: ``bkg_yields`` (expected events per background), ``hh_weights`` (M_hh, 3)
    K-factor-scaled weights in the (kl=1, 0, 2) basis, ``backgrounds``, ``signal``.
    """

    def __init__(
        self,
        split: SplitDataset,
        nuisance_model: NuisanceModel | None = None,
        hh_k_factor: float = 1.0,
        feature_stats: FeatureStats | None = None,
        event_scores: dict[str, np.ndarray] | None = None,
    ) -> None:
        self.split = split
        self.nuisance_model = nuisance_model or StatOnlyNuisanceModel()
        self.hh_k_factor = float(hh_k_factor)
        self.feature_stats = feature_stats
        self.backgrounds = split.backgrounds
        self.signal = split.signal
        self.event_scores = event_scores

        # Precompute background yields, nominal CDFs, and optional defensive IS proposals
        self.bkg_yields: dict[str, float] = {}
        self.bkg_uniform: dict[str, bool] = {}
        self.bkg_cdfs: dict[str, np.ndarray] = {}
        self.bkg_prop_cdfs: dict[str, np.ndarray] = {}
        self.bkg_prop_iw: dict[str, np.ndarray] = {}
        for b in self.backgrounds:
            pool = split.processes[b]
            w = pool.weights[:, 0].astype(np.float64)
            self.bkg_yields[b] = float(w.sum())
            is_unif = bool(np.allclose(w, w[0], rtol=1e-6, atol=0.0))
            self.bkg_uniform[b] = is_unif
            p_b = np.maximum(w, 0.0)
            p_b_sum = float(p_b.sum())
            p_b = p_b / p_b_sum if p_b_sum > 0.0 else np.full(len(w), 1.0 / max(len(w), 1), dtype=np.float64)
            if not is_unif:
                self.bkg_cdfs[b] = np.cumsum(p_b)
            if event_scores is not None and b in event_scores:
                s_b = np.maximum(np.asarray(event_scores[b], dtype=np.float64), 0.0)
                if s_b.shape != (pool.num_events,):
                    raise ValueError(f"event_scores[{b}] must have shape ({pool.num_events},), got {s_b.shape}")
                ws = p_b * s_b
                ws_sum = float(ws.sum())
                q_score = ws / ws_sum if ws_sum > 0.0 else p_b
                q_b = 0.5 * p_b + 0.5 * q_score
                self.bkg_prop_cdfs[b] = np.cumsum(q_b) / q_b.sum()
                self.bkg_prop_iw[b] = np.where(q_b > 0.0, p_b / np.maximum(q_b, 1e-12), 0.0)

        sig_pool = split.processes[self.signal]
        self.hh_weights = sig_pool.weights * self.hh_k_factor  # (M_hh, 3) float64: nom, kl0, kl2
        self.hh_yield_sums = self.hh_weights.sum(axis=0)  # [sum_nom, sum_kl0, sum_kl2]
        # Fixed envelope proposal for importance-weighted Stage 1
        self.hh_env_weights = np.maximum(np.max(np.abs(self.hh_weights), axis=1), 1e-12)
        self.hh_env_sum = float(self.hh_env_weights.sum())
        self.hh_env_cdf = np.cumsum(self.hh_env_weights) / self.hh_env_sum
        self.hh_scores: np.ndarray | None = None
        self.hh_env_prop_cdf: np.ndarray | None = None
        self.hh_env_prop_iw: np.ndarray | None = None
        if event_scores is not None and self.signal in event_scores:
            s_hh = np.maximum(np.asarray(event_scores[self.signal], dtype=np.float64), 0.0)
            if s_hh.shape != (sig_pool.num_events,):
                raise ValueError(f"event_scores[{self.signal}] must have shape ({sig_pool.num_events},), got {s_hh.shape}")
            self.hh_scores = s_hh
            p_env = self.hh_env_weights / self.hh_env_sum
            ws_env = p_env * s_hh
            ws_env_sum = float(ws_env.sum())
            q_env_score = ws_env / ws_env_sum if ws_env_sum > 0.0 else p_env
            q_env = 0.5 * p_env + 0.5 * q_env_score
            self.hh_env_prop_cdf = np.cumsum(q_env) / q_env.sum()
            self.hh_env_prop_iw = p_env / np.maximum(q_env, 1e-12)

        # Analytic per-slot HH sampling (see ``_hh_indices_analytic``): prefix sums of the three basis columns
        # (and of basis x score for classifier IS) so the kl-dependent CDF is evaluated on demand.
        self.hh_analytic = True  # set False to force the dense reference path (tests / debugging)
        b3 = self.hh_weights
        self._hh_P = np.cumsum(b3, axis=0)
        self._hh_S = self._hh_P[-1].copy()
        if self.hh_scores is not None:
            self._hh_Q = np.cumsum(b3 * self.hh_scores[:, None], axis=0)
            self._hh_T = self._hh_Q[-1].copy()
        # Events whose clamped weight max(c(kl).b, 0) can differ from c(kl).b for some kl in the validated
        # range: w(kl) = a2 kl^2 + a1 kl + a0 is a quadratic, so its minimum over [lo, hi] is at an end point
        # or the vertex. (A tiny negative-weight tail: 2 of 27690 events in the production pool, ~1e-10.)
        lo, hi = self._hh_kl_range = (-20.0, 20.0)
        a2 = -b3[:, 0] + 0.5 * b3[:, 1] + 0.5 * b3[:, 2]
        a1 = 2.0 * b3[:, 0] - 1.5 * b3[:, 1] - 0.5 * b3[:, 2]
        a0 = b3[:, 1]
        wmin = np.minimum(a2 * lo * lo + a1 * lo + a0, a2 * hi * hi + a1 * hi + a0)
        with np.errstate(divide="ignore", invalid="ignore"):
            vtx = np.where(a2 > 0.0, -a1 / (2.0 * a2), lo)
        vtx = np.clip(vtx, lo, hi)
        wmin = np.minimum(wmin, a2 * vtx * vtx + a1 * vtx + a0)
        scale = np.maximum(np.abs(b3).max(axis=1), 1e-300)
        self._hh_neg = np.nonzero(wmin < 1e-9 * scale)[0]  # sorted candidate event indices (superset is harmless)

    def total_bkg_yield(self, psi: dict[str, float] | None = None) -> float:
        """Expected total background events, with the nuisance rate multipliers of ``psi`` applied."""
        return sum(
            self.bkg_yields[b] * self.nuisance_model.process_rate_multiplier(b, psi)
            for b in self.backgrounds
        )

    def hh_expected_yield(
        self,
        mu_hh: np.ndarray | float,
        kappa_lambda: np.ndarray | float,
        psi: dict[str, float] | None = None,
    ) -> np.ndarray:
        """Expected HH events mu * rate(psi) * sum_j c_j(kl) * sum_i w_ij (broadcasts over mu, kl)."""
        c_nom, c_kl0, c_kl2 = hh_reweight_coefficients(kappa_lambda)
        rate = self.nuisance_model.process_rate_multiplier(self.signal, psi)
        return (
            np.asarray(mu_hh, dtype=np.float64)
            * rate
            * (
                self.hh_yield_sums[0] * c_nom
                + self.hh_yield_sums[1] * c_kl0
                + self.hh_yield_sums[2] * c_kl2
            )
        )

    def _draw_process_indices(
        self,
        proc_name: str,
        n_draw: int,
        kappa_lambda: float,
        rng: np.random.Generator,
    ) -> np.ndarray:
        if n_draw <= 0:
            return np.empty(0, dtype=np.int64)
        pool = self.split.processes[proc_name]
        if proc_name == self.signal:
            w = compute_hh_weights(self.hh_weights, mu_hh=1.0, kappa_lambda=kappa_lambda)
            w_sum = w.sum()
            if w_sum <= 0.0:
                return rng.integers(0, pool.num_events, size=n_draw, dtype=np.int64)
            cdf = np.cumsum(w) / w_sum
            return np.searchsorted(cdf, rng.uniform(0.0, 1.0, size=n_draw), side="right").clip(
                0, pool.num_events - 1
            )
        if self.bkg_uniform[proc_name]:
            return rng.integers(0, pool.num_events, size=n_draw, dtype=np.int64)
        cdf = self.bkg_cdfs[proc_name]
        return np.searchsorted(cdf, rng.uniform(0.0, 1.0, size=n_draw), side="right").clip(
            0, pool.num_events - 1
        )

    def _hh_indices_reference(self, kls: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Dense reference HH event sampling: per slot, build the clamped weight vector over all HH events,
        its (importance-score mixed) CDF, and invert it at ``u``. O(slots x M_hh) in float64.

        Returns ``(event_index (n,), importance ratio p/q (n,))`` (ratio = 1 without ``event_scores``).
        """
        n_events = self.split.processes[self.signal].num_events
        c_nom, c_kl0, c_kl2 = hh_reweight_coefficients(kls)
        chunk_size = 64  # keeps temporary memory bounded
        ev_indices = np.empty(len(kls), dtype=np.int64)
        hh_iw = np.ones(len(kls), dtype=np.float64)
        for start in range(0, len(kls), chunk_size):
            end = min(start + chunk_size, len(kls))
            w_chunk = (
                c_nom[start:end, None] * self.hh_weights[None, :, 0]
                + c_kl0[start:end, None] * self.hh_weights[None, :, 1]
                + c_kl2[start:end, None] * self.hh_weights[None, :, 2]
            )
            w_chunk = np.maximum(w_chunk, 0.0)
            w_sums = w_chunk.sum(axis=1, keepdims=True)
            # Guard against degenerate zero-sum weights
            zero_mask = w_sums[:, 0] <= 0.0
            if np.any(zero_mask):
                w_chunk[zero_mask] = 1.0
                w_sums[zero_mask] = float(n_events)
            p_chunk = w_chunk / w_sums
            u_chunk = u[start:end, None]
            if self.hh_scores is not None:
                ws_chunk = p_chunk * self.hh_scores[None, :]
                ws_sums = ws_chunk.sum(axis=1, keepdims=True)
                q_score = np.where(ws_sums > 0.0, ws_chunk / np.maximum(ws_sums, 1e-12), p_chunk)
                q_chunk = 0.5 * p_chunk + 0.5 * q_score
                cdf_chunk = np.cumsum(q_chunk, axis=1)
                ev_sub = (u_chunk >= cdf_chunk).sum(axis=1).clip(0, n_events - 1)
                row_ar = np.arange(end - start)
                hh_iw[start:end] = p_chunk[row_ar, ev_sub] / np.maximum(q_chunk[row_ar, ev_sub], 1e-12)
            else:
                cdf_chunk = np.cumsum(p_chunk, axis=1)
                ev_sub = (u_chunk >= cdf_chunk).sum(axis=1).clip(0, n_events - 1)
            ev_indices[start:end] = ev_sub
        return ev_indices, hh_iw

    def _hh_indices_analytic(self, kls: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """Same sampling as ``_hh_indices_reference`` without building any (slots x M_hh) array.

        The HH weight is linear in the three basis columns, w_i(kl) = c(kl) . b_i, so the (unnormalised) prefix
        sum of the clamped weights is ``c . P_j`` (P = cumulative sum of the basis columns, precomputed) plus a
        relu correction over the few events whose weight can be negative (``_hh_neg``). With classifier IS,
        q = 0.5 w/W + 0.5 w s/WS (W = sum w, WS = sum w s), whose CDF is likewise a combination of prefix sums
        of the basis and of basis x score. The smallest j with CDF_j > u (== the reference's
        ``(u >= cdf).sum()``) is found by a vectorised binary search, O(slots x log M_hh).

        Equal to the reference up to float64 rounding of the CDF (~1e-13 relative), i.e. the selected index
        differs only if u falls within ~1e-13 of a CDF boundary (probability ~1e-9 per batch). Returns ``None``
        (caller uses the reference) when its assumptions do not hold: kl outside the validated range, or
        degenerate weight sums.
        """
        lo_kl, hi_kl = self._hh_kl_range
        n = len(kls)
        n_events = self.hh_weights.shape[0]
        if n == 0 or not (np.all(kls >= lo_kl) and np.all(kls <= hi_kl)):
            return None
        c = np.stack(hh_reweight_coefficients(kls), axis=1)  # (n, 3) float64
        use_scores = self.hh_scores is not None
        neg_idx = self._hh_neg
        if len(neg_idx):
            neg = np.maximum(-(c @ self.hh_weights[neg_idx].T), 0.0)  # (n, n_neg): relu(-w) of candidates
            cum_neg = np.concatenate([np.zeros((n, 1)), np.cumsum(neg, axis=1)], axis=1)
            w_tot = c @ self._hh_S + cum_neg[:, -1]
            if use_scores:
                cum_neg_s = np.concatenate(
                    [np.zeros((n, 1)), np.cumsum(neg * self.hh_scores[neg_idx][None, :], axis=1)], axis=1
                )
                ws_tot = c @ self._hh_T + cum_neg_s[:, -1]
        else:
            w_tot = c @ self._hh_S
            if use_scores:
                ws_tot = c @ self._hh_T
        if not (np.all(np.isfinite(w_tot)) and np.all(w_tot > 0.0)):
            return None
        if use_scores and not (np.all(np.isfinite(ws_tot)) and np.all(ws_tot > 1e-9 * w_tot)):
            return None

        lo = np.zeros(n, dtype=np.int64)
        hi = np.full(n, n_events, dtype=np.int64)
        rows = np.arange(n)
        a = (0.5 if use_scores else 1.0) / w_tot
        b = 0.5 / ws_tot if use_scores else None
        for _ in range(int(np.ceil(np.log2(n_events + 1))) + 1):
            mid = (lo + hi) >> 1
            m = np.minimum(mid, n_events - 1)
            pc = (c * self._hh_P[m]).sum(axis=1)
            if len(neg_idx):
                k = np.searchsorted(neg_idx, m, side="right")
                pc = pc + cum_neg[rows, k]
            cdf = a * pc
            if use_scores:
                qc = (c * self._hh_Q[m]).sum(axis=1)
                if len(neg_idx):
                    qc = qc + cum_neg_s[rows, k]
                cdf = cdf + b * qc
            above = cdf > u
            active = lo < hi
            hi = np.where(active & above, mid, hi)
            lo = np.where(active & ~above, mid + 1, lo)
        ev = np.minimum(lo, n_events - 1)
        iw = np.ones(n, dtype=np.float64)
        if use_scores:
            w_i = np.maximum((c * self.hh_weights[ev]).sum(axis=1), 0.0)
            p_i = w_i / w_tot
            q_i = 0.5 * p_i + 0.5 * w_i * self.hh_scores[ev] / ws_tot
            iw = p_i / np.maximum(q_i, 1e-12)
        return ev, iw

    def sample_small_sets_batch(
        self,
        theta: np.ndarray,
        set_sizes: np.ndarray,
        rng: np.random.Generator,
        psi: NuisanceSample | None = None,
        return_is_weights: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample a batch of small sets (N = ``set_sizes[b]``, up to M) for Stage 1.

        For each slot the process is drawn with probability proportional to its expected yield
        at (theta_b, psi_b) and the event from that process (HH events reweighted to theta_b's kl).
        With ``return_is_weights`` a fourth tensor (B,) of per-set importance weights is returned
        (all ones unless ``event_scores`` were given).

        Args:
            theta: (B, 2) physical (mu, kl); set_sizes: (B,) ints in [1, M]; psi: nuisance sample.

        Returns:
            jet_feats: (B, N_pad, max_jets, F_jet) float32
            jet_mask:  (B, N_pad, max_jets) bool
            evt_feats: (B, N_pad, F_evt) float32
            (padding slots, index >= set_size, are zero and must be masked via the set size).
        """
        batch_size = int(theta.shape[0])
        max_n = int(set_sizes.max())

        # Compute per-process probabilities for each set in the batch
        proc_names = list(self.backgrounds) + [self.signal]
        n_procs = len(proc_names)
        yields = np.empty((batch_size, n_procs), dtype=np.float64)

        for idx, b in enumerate(self.backgrounds):
            if psi is not None and psi.values:
                mults = self.nuisance_model.rate_multipliers(b, psi, batch_size)
            else:
                mults = 1.0
            yields[:, idx] = self.bkg_yields[b] * mults

        hh_y = self.hh_expected_yield(theta[:, 0], theta[:, 1])
        if psi is not None and psi.values:
            hh_mults = self.nuisance_model.rate_multipliers(self.signal, psi, batch_size)
            hh_y = hh_y * hh_mults
        yields[:, -1] = np.maximum(hh_y, 0.0)

        probs = yields / yields.sum(axis=1, keepdims=True)
        cdfs = np.cumsum(probs, axis=1)
        u = rng.uniform(0.0, 1.0, size=(batch_size, max_n))
        # Which process each slot (b, r) belongs to
        proc_ids = (u[..., None] >= cdfs[:, None, :]).sum(axis=-1).clip(0, n_procs - 1)

        sample_pool = self.split.processes[self.signal]
        max_jets = sample_pool.jet_features.shape[1]
        f_jet = sample_pool.jet_features.shape[2]
        f_evt = sample_pool.evt_features.shape[1]

        out_jets = np.zeros((batch_size, max_n, max_jets, f_jet), dtype=np.float32)
        out_jmask = np.zeros((batch_size, max_n, max_jets), dtype=bool)
        out_evts = np.zeros((batch_size, max_n, f_evt), dtype=np.float32)

        slot_valid = np.arange(max_n)[None, :] < set_sizes[:, None]
        slot_ratios = np.ones((batch_size, max_n), dtype=np.float64)

        # Sample background slots in bulk per process
        for pid, b in enumerate(self.backgrounds):
            mask_pb = slot_valid & (proc_ids == pid)
            rows, cols = np.nonzero(mask_pb)
            if len(rows) == 0:
                continue
            pool = self.split.processes[b]
            if b in self.bkg_prop_cdfs:
                ev_idx = np.searchsorted(
                    self.bkg_prop_cdfs[b], rng.uniform(0.0, 1.0, size=len(rows)), side="right"
                ).clip(0, pool.num_events - 1)
                slot_ratios[rows, cols] = self.bkg_prop_iw[b][ev_idx]
            else:
                ev_idx = self._draw_process_indices(b, len(rows), 1.0, rng)
            out_jets[rows, cols] = pool.jet_features[ev_idx]
            out_jmask[rows, cols] = pool.jet_mask[ev_idx]
            out_evts[rows, cols] = pool.evt_features[ev_idx]

        # Sample HH slots (weighted by kappa_lambda for each specific set)
        hh_pid = n_procs - 1
        mask_hh = slot_valid & (proc_ids == hh_pid)
        hh_rows, hh_cols = np.nonzero(mask_hh)
        if len(hh_rows) > 0:
            kls = theta[hh_rows, 1]
            hh_pool = self.split.processes[self.signal]
            # One flat uniform draw: consumes the rng stream exactly like per-chunk (chunk, 1) draws.
            u_hh = rng.uniform(0.0, 1.0, size=len(hh_rows))
            res = self._hh_indices_analytic(kls, u_hh) if self.hh_analytic else None
            if res is None:  # analytic path not applicable (degenerate weights / kl out of validated range)
                res = self._hh_indices_reference(kls, u_hh)
            ev_indices, hh_iw = res

            out_jets[hh_rows, hh_cols] = hh_pool.jet_features[ev_indices]
            out_jmask[hh_rows, hh_cols] = hh_pool.jet_mask[ev_indices]
            out_evts[hh_rows, hh_cols] = hh_pool.evt_features[ev_indices]
            slot_ratios[hh_rows, hh_cols] = hh_iw

        if return_is_weights:
            is_weights = np.prod(slot_ratios, axis=1).astype(np.float32)
            return (
                torch.from_numpy(out_jets),
                torch.from_numpy(out_jmask),
                torch.from_numpy(out_evts),
                torch.from_numpy(is_weights),
            )
        return (
            torch.from_numpy(out_jets),
            torch.from_numpy(out_jmask),
            torch.from_numpy(out_evts),
        )

    def sample_small_sets_importance_weighted(
        self,
        theta: np.ndarray,
        set_sizes: np.ndarray,
        rng: np.random.Generator,
        psi: NuisanceSample | None = None,
        sig_proposal_frac: float = 0.5,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample Stage 1 sets from a fixed 50/50 bkg/HH proposal q_0 and return exact IW weights.

        Each slot is signal with probability ``sig_proposal_frac`` (drawn from a fixed |weight|-envelope
        over HH events) and otherwise background (drawn from the nominal background mixture); the
        per-set weight is prod_slots p(slot | theta, psi) / q_0(slot), so that
        E_q0[w * f] = E_p[f]. Eliminates per-theta CDF resampling and supports signed event weights.
        Shape nuisances re-featurise the shifted jets and zero the weight of events that no longer
        pass the 2b+2tau tag selection.
        Returns (jet_feats, jet_mask, evt_feats, iw_weights) with iw_weights shape (B,).
        """
        batch_size = int(theta.shape[0])
        max_n = int(set_sizes.max())

        # Compute total expected yield Lambda(theta, psi) per set
        total_bkg_nom = self.total_bkg_yield(None)
        bkg_yields_mat = np.empty((batch_size, len(self.backgrounds)), dtype=np.float64)
        for idx, b in enumerate(self.backgrounds):
            if psi is not None and psi.values:
                mults = self.nuisance_model.rate_multipliers(b, psi, batch_size)
            else:
                mults = 1.0
            bkg_yields_mat[:, idx] = self.bkg_yields[b] * mults

        hh_y = self.hh_expected_yield(theta[:, 0], theta[:, 1])
        if psi is not None and psi.values:
            hh_mults = self.nuisance_model.rate_multipliers(self.signal, psi, batch_size)
        else:
            hh_mults = np.ones(batch_size, dtype=np.float64)
        hh_y = hh_y * hh_mults
        lam_total = np.maximum(bkg_yields_mat.sum(axis=1) + hh_y, 1e-12)

        sample_pool = self.split.processes[self.signal]
        max_jets = sample_pool.jet_features.shape[1]
        f_jet = sample_pool.jet_features.shape[2]
        f_evt = sample_pool.evt_features.shape[1]

        out_jets = np.zeros((batch_size, max_n, max_jets, f_jet), dtype=np.float32)
        out_jmask = np.zeros((batch_size, max_n, max_jets), dtype=bool)
        out_evts = np.zeros((batch_size, max_n, f_evt), dtype=np.float32)
        use_shape = (
            self.nuisance_model.has_shape_nuisances()
            and self.feature_stats is not None
            and psi is not None
            and "jes_scale" in psi.values
        )
        out_raw = np.zeros((batch_size, max_n, max_jets, 6), dtype=np.float32) if use_shape else None

        slot_valid = np.arange(max_n)[None, :] < set_sizes[:, None]
        is_sig = rng.uniform(0.0, 1.0, size=(batch_size, max_n)) < sig_proposal_frac
        slot_ratios = np.ones((batch_size, max_n), dtype=np.float64)

        # Background slots drawn from fixed nominal background mixture q_0
        bkg_probs = np.array([self.bkg_yields[b] for b in self.backgrounds], dtype=np.float64)
        bkg_probs = bkg_probs / max(bkg_probs.sum(), 1e-12)
        bkg_cdf = np.cumsum(bkg_probs)

        bkg_rows, bkg_cols = np.nonzero(slot_valid & (~is_sig))
        if len(bkg_rows) > 0:
            pids = np.searchsorted(bkg_cdf, rng.uniform(0.0, 1.0, size=len(bkg_rows)), side="right").clip(
                0, len(self.backgrounds) - 1
            )
            for pid, b in enumerate(self.backgrounds):
                sel = pids == pid
                if not np.any(sel):
                    continue
                r_sub = bkg_rows[sel]
                c_sub = bkg_cols[sel]
                pool = self.split.processes[b]
                if b in self.bkg_prop_cdfs:
                    ev_idx = np.searchsorted(
                        self.bkg_prop_cdfs[b], rng.uniform(0.0, 1.0, size=len(r_sub)), side="right"
                    ).clip(0, pool.num_events - 1)
                    ev_iw = self.bkg_prop_iw[b][ev_idx]
                else:
                    ev_idx = self._draw_process_indices(b, len(r_sub), 1.0, rng)
                    ev_iw = 1.0
                out_jmask[r_sub, c_sub] = pool.jet_mask[ev_idx]
                if use_shape:
                    out_raw[r_sub, c_sub] = pool.raw_jets[ev_idx]
                else:
                    out_jets[r_sub, c_sub] = pool.jet_features[ev_idx]
                    out_evts[r_sub, c_sub] = pool.evt_features[ev_idx]
                mult_b = bkg_yields_mat[r_sub, pid] / max(self.bkg_yields[b], 1e-12)
                slot_ratios[r_sub, c_sub] = ev_iw * (mult_b * total_bkg_nom) / (
                    (1.0 - sig_proposal_frac) * lam_total[r_sub]
                )

        # Signal slots drawn from fixed HH envelope q_0 (optionally tilted by defensive IS)
        sig_rows, sig_cols = np.nonzero(slot_valid & is_sig)
        if len(sig_rows) > 0:
            if self.hh_env_prop_cdf is not None and self.hh_env_prop_iw is not None:
                ev_idx = np.searchsorted(
                    self.hh_env_prop_cdf, rng.uniform(0.0, 1.0, size=len(sig_rows)), side="right"
                ).clip(0, sample_pool.num_events - 1)
                ev_iw = self.hh_env_prop_iw[ev_idx]
            else:
                ev_idx = np.searchsorted(
                    self.hh_env_cdf, rng.uniform(0.0, 1.0, size=len(sig_rows)), side="right"
                ).clip(0, sample_pool.num_events - 1)
                ev_iw = 1.0
            out_jmask[sig_rows, sig_cols] = sample_pool.jet_mask[ev_idx]
            if use_shape:
                out_raw[sig_rows, sig_cols] = sample_pool.raw_jets[ev_idx]
            else:
                out_jets[sig_rows, sig_cols] = sample_pool.jet_features[ev_idx]
                out_evts[sig_rows, sig_cols] = sample_pool.evt_features[ev_idx]

            w_target = compute_hh_weights(
                self.hh_weights[ev_idx],
                mu_hh=theta[sig_rows, 0],
                kappa_lambda=theta[sig_rows, 1],
                clamp_negative=False,
            ) * hh_mults[sig_rows]
            slot_ratios[sig_rows, sig_cols] = ev_iw * (w_target * self.hh_env_sum) / (
                sig_proposal_frac * self.hh_env_weights[ev_idx] * lam_total[sig_rows]
            )

        if use_shape and out_raw is not None:
            v_r, v_c = np.nonzero(slot_valid)
            shifted_raw = apply_shape_nuisance_to_raw_jets(
                out_raw[v_r, v_c],
                out_jmask[v_r, v_c],
                jes_scale=psi.values["jes_scale"][v_r],
                tes_scale=psi.values["tes_scale"][v_r],
                jer_sigma=psi.values["jer_scale"][v_r],
                rng=rng,
            )
            jf_s, ef_s, pass_w = featurize_raw_jets(shifted_raw, out_jmask[v_r, v_c], self.feature_stats)
            out_jets[v_r, v_c] = jf_s
            out_evts[v_r, v_c] = ef_s
            # Events no longer passing the 2b+2tau tag selection after JES/TES/JER shifts have zero acceptance
            slot_ratios[v_r, v_c] = np.where(pass_w, slot_ratios[v_r, v_c], 0.0)

        iw_weights = np.prod(slot_ratios, axis=1).astype(np.float32)
        return (
            torch.from_numpy(out_jets),
            torch.from_numpy(out_jmask),
            torch.from_numpy(out_evts),
            torch.from_numpy(iw_weights),
        )

    def sample_aggregated_datasets(
        self,
        embeddings: dict[str, np.ndarray],
        prior: UniformPrior2D,
        n_datasets: int,
        rng: np.random.Generator,
        fixed_thetas: np.ndarray | None = None,
        mc_bootstrap: bool = False,
        device: torch.device | None = None,
        batch_size: int = 256,
    ) -> dict[str, np.ndarray]:
        """Draw ``n_datasets`` pseudo-datasets and return their aggregates from cached embeddings.

        Convenience wrapper around ``VectorizedAggregateSampler.sample_datasets`` (see there for the
        returned dict). ``fixed_thetas`` (n, 2) overrides prior sampling.
        """
        agg_sampler = VectorizedAggregateSampler(
            process_sampler=self,
            embeddings=embeddings,
            device=device or torch.device("cpu"),
        )
        return agg_sampler.sample_datasets(
            prior=prior,
            n_datasets=n_datasets,
            rng=rng,
            fixed_thetas=fixed_thetas,
            mc_bootstrap=mc_bootstrap,
            batch_size=batch_size,
        )

    def sample_aggregated_datasets_with_shape(
        self,
        shape_basis: dict[str, dict[str, np.ndarray]],
        prior: UniformPrior2D,
        n_datasets: int,
        rng: np.random.Generator,
        jes_sigma: float,
        tes_sigma: float,
        fixed_thetas: np.ndarray | None = None,
        mc_bootstrap: bool = False,
        device: torch.device | None = None,
        batch_size: int = 256,
    ) -> dict[str, np.ndarray]:
        """Like ``sample_aggregated_datasets`` but using a JES/TES shape basis (see ``stages._build_shape_basis``)
        so that embeddings and acceptance shift continuously with the sampled nuisances."""
        agg_sampler = VectorizedAggregateSampler(
            process_sampler=self,
            shape_basis=shape_basis,
            jes_sigma=jes_sigma,
            tes_sigma=tes_sigma,
            device=device or torch.device("cpu"),
        )
        return agg_sampler.sample_datasets(
            prior=prior,
            n_datasets=n_datasets,
            rng=rng,
            fixed_thetas=fixed_thetas,
            mc_bootstrap=mc_bootstrap,
            batch_size=batch_size,
        )


class VectorizedAggregateSampler:
    """GPU/CPU-vectorized sampler of dataset aggregates (theta, T_bar, N, N_hh).

    Built from a ``ProcessSampler`` plus either cached per-event ``embeddings`` (per process, shape
    (n_events, l)) or a ``shape_basis`` for shape nuisances (exactly one must be given). Used for
    Stage 2 caching and for on-the-fly Stage 3 batches.
    """

    def __init__(
        self,
        process_sampler: ProcessSampler,
        embeddings: dict[str, np.ndarray] | None = None,
        shape_basis: dict[str, dict[str, np.ndarray]] | None = None,
        jes_sigma: float = 0.03,
        tes_sigma: float = 0.03,
        device: torch.device | None = None,
    ) -> None:
        if (embeddings is None) == (shape_basis is None):
            raise ValueError("Provide exactly one of embeddings or shape_basis.")
        self.ps = process_sampler
        self.device = device or torch.device("cpu")
        self.has_shape = shape_basis is not None
        self.jes_sigma = max(float(jes_sigma), 1e-6)
        self.tes_sigma = max(float(tes_sigma), 1e-6)

        self.bkg_w: dict[str, torch.Tensor] = {}
        self.bkg_emb: dict[str, torch.Tensor] = {}
        self.pass_basis: dict[str, tuple[torch.Tensor, ...]] = {}

        if self.has_shape:
            assert shape_basis is not None
            first = next(iter(shape_basis.values()))
            self.embed_dim = int(first["emb_0"].shape[1])
            for pname in list(self.ps.backgrounds) + [self.ps.signal]:
                sb = shape_basis[pname]
                e_cat = np.concatenate([sb["emb_0"], sb["d_jes"], sb["d_tes"]], axis=1).astype(np.float32)
                t_e = torch.from_numpy(e_cat).to(self.device)
                t_p = tuple(
                    torch.from_numpy(sb[k].astype(np.float32)).to(self.device)
                    for k in ("pass_0", "pass_jes_p", "pass_jes_m", "pass_tes_p", "pass_tes_m")
                )
                self.pass_basis[pname] = t_p
                if pname == self.ps.signal:
                    self.sig_emb = t_e
                else:
                    self.bkg_emb[pname] = t_e
                    self.bkg_w[pname] = torch.from_numpy(
                        self.ps.split.processes[pname].weights[:, 0].astype(np.float32)
                    ).to(self.device)
        else:
            assert embeddings is not None
            self.embed_dim = int(next(iter(embeddings.values())).shape[1])
            for b in self.ps.backgrounds:
                self.bkg_emb[b] = torch.from_numpy(np.asarray(embeddings[b], dtype=np.float32)).to(self.device)
                self.bkg_w[b] = torch.from_numpy(
                    self.ps.split.processes[b].weights[:, 0].astype(np.float32)
                ).to(self.device)
            self.sig_emb = torch.from_numpy(np.asarray(embeddings[self.ps.signal], dtype=np.float32)).to(self.device)

        self.sig_hh_w = torch.from_numpy(self.ps.hh_weights.astype(np.float32)).to(self.device)

        # Split-K layout of every embedding table (zero-padded to a multiple of S rows, built once). Only the
        # *count matrix* and these copies are padded; Poisson draws use the unpadded rates, so the RNG stream
        # is identical to the dense implementation.
        self.split_k = int(getattr(self, "split_k", 32))
        for b in self.ps.backgrounds:
            self.bkg_emb[b] = self._pad_split_k(self.bkg_emb[b])
        self.sig_emb = self._pad_split_k(self.sig_emb)

    def _pad_split_k(self, emb: torch.Tensor) -> torch.Tensor:
        """Zero-pad rows to a multiple of ``min(split_k, n)`` (the block count used by ``_splitk_matmul``)."""
        n = emb.shape[0]
        s = min(self.split_k, max(n, 1))
        pad = (-n) % s
        if pad:
            emb = torch.cat([emb, emb.new_zeros(pad, emb.shape[1])])
        return emb

    def _splitk_matmul(self, k: torch.Tensor, emb_pad: torch.Tensor) -> torch.Tensor:
        """``k @ emb`` for counts k (B, K) and the padded table from ``_pad_split_k`` as a batched split-K product.

        The dense (B, K) @ (K, l) matmul with K ~ 3e5 is very slow on MPS; splitting K into S blocks, a bmm
        and a sum over blocks is ~8x faster. Equal to the dense product up to fp32 summation order.
        """
        n_rows, k_pad = k.shape[1], emb_pad.shape[0]
        s = min(self.split_k, max(n_rows, 1))
        if k_pad != n_rows:
            k = torch.nn.functional.pad(k, (0, k_pad - n_rows))
        b = k.shape[0]
        k3 = k.view(b, s, k_pad // s).transpose(0, 1)
        return torch.bmm(k3, emb_pad.view(s, k_pad // s, -1)).sum(0)

    @torch.no_grad()
    def sample_batch(
        self,
        batch_size: int,
        prior: UniformPrior2D,
        rng: np.random.Generator,
        mc_bootstrap: bool = False,
        fixed_thetas: np.ndarray | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample a batch of (theta, T_bar, N, N_hh) directly on ``self.device``.

        theta ~ prior (or ``fixed_thetas``), psi ~ nuisance prior. Each MC event i is included
        k_i ~ Poisson(w_i(theta, psi)) times (with ``mc_bootstrap`` the rates are first multiplied by
        independent Poisson(1) draws to propagate MC statistics). T_bar is the mean embedding of
        the drawn events, N the total count and N_hh the signal count. Shapes: (B, 2), (B, l), (B,), (B,).

        Batches larger than ``self.max_chunk`` sets are processed in chunks with a device sync in
        between: one (B x n_events) Poisson draw + matmul for B=256 and ~3e5-event pools is long
        enough that macOS kills it on MPS ("Impacting Interactivity").
        """
        if fixed_thetas is not None:
            thetas_np = np.asarray(fixed_thetas, dtype=np.float32)
            batch_size = int(thetas_np.shape[0])
        else:
            thetas_np = prior.sample(batch_size, rng).astype(np.float32)

        max_chunk = int(getattr(self, "max_chunk", 32))
        if batch_size > max_chunk:
            parts = []
            for start in range(0, batch_size, max_chunk):
                parts.append(
                    self.sample_batch(
                        max_chunk, prior, rng, mc_bootstrap=mc_bootstrap,
                        fixed_thetas=thetas_np[start : start + max_chunk],
                    )
                )
                if torch.device(self.device).type == "mps":
                    torch.mps.synchronize()
            return tuple(torch.cat([part[i] for part in parts], dim=0) for i in range(4))

        psi_sample = self.ps.nuisance_model.sample_prior(batch_size, rng)
        theta_t = torch.from_numpy(thetas_np).to(self.device)

        if self.has_shape:
            d_jes = torch.from_numpy(
                ((psi_sample.values["jes_scale"] - 1.0) / self.jes_sigma).astype(np.float32)
            ).to(self.device)
            d_tes = torch.from_numpy(
                ((psi_sample.values["tes_scale"] - 1.0) / self.tes_sigma).astype(np.float32)
            ).to(self.device)
            abs_j = d_jes.abs().unsqueeze(1)
            abs_t = d_tes.abs().unsqueeze(1)
            pos_j = (d_jes >= 0.0).unsqueeze(1)
            pos_t = (d_tes >= 0.0).unsqueeze(1)

            def _acc(pname: str) -> torch.Tensor:
                p0, pjp, pjm, ptp, ptm = self.pass_basis[pname]
                pj = torch.where(pos_j, pjp.unsqueeze(0), pjm.unsqueeze(0))
                pt = torch.where(pos_t, ptp.unsqueeze(0), ptm.unsqueeze(0))
                return (p0.unsqueeze(0) + abs_j * (pj - p0.unsqueeze(0)) + abs_t * (pt - p0.unsqueeze(0))).clamp(0.0, 1.0)

        sum_emb = torch.zeros((batch_size, self.embed_dim), dtype=torch.float32, device=self.device)
        n_tot = torch.zeros(batch_size, dtype=torch.long, device=self.device)

        for b in self.ps.backgrounds:
            if psi_sample.values:
                mults_np = np.array(
                    [self.ps.nuisance_model.process_rate_multiplier(b, psi_sample.slice(i)) for i in range(batch_size)],
                    dtype=np.float32,
                )
            else:
                mults_np = np.ones(batch_size, dtype=np.float32)
            mult_t = torch.from_numpy(mults_np).to(self.device).unsqueeze(1)
            rates = self.bkg_w[b].unsqueeze(0) * mult_t
            if self.has_shape:
                rates = rates * _acc(b)
            if mc_bootstrap:
                rates = rates * torch.poisson(torch.ones_like(rates))
            k = torch.poisson(rates.clamp(min=0.0))
            n_tot = n_tot + k.sum(dim=1).long()
            proj = self._splitk_matmul(k, self.bkg_emb[b])
            if self.has_shape:
                d = self.embed_dim
                sum_emb = sum_emb + proj[:, :d] + d_jes.unsqueeze(1) * proj[:, d : 2 * d] + d_tes.unsqueeze(1) * proj[:, 2 * d :]
            else:
                sum_emb = sum_emb + proj

        kl_np = thetas_np[:, 1].astype(np.float64)
        c_nom, c_kl0, c_kl2 = hh_reweight_coefficients(kl_np)
        c_mat = torch.from_numpy(np.stack([c_nom, c_kl0, c_kl2], axis=-1).astype(np.float32)).to(self.device)
        mu_t = theta_t[:, 0].unsqueeze(1)
        if psi_sample.values:
            s_mult_np = np.array(
                [self.ps.nuisance_model.process_rate_multiplier(self.ps.signal, psi_sample.slice(i)) for i in range(batch_size)],
                dtype=np.float32,
            )
        else:
            s_mult_np = np.ones(batch_size, dtype=np.float32)
        s_mult_t = torch.from_numpy(s_mult_np).to(self.device).unsqueeze(1)
        rates_s = mu_t * (c_mat @ self.sig_hh_w.T) * s_mult_t
        if self.has_shape:
            rates_s = rates_s * _acc(self.ps.signal)
        if mc_bootstrap:
            rates_s = rates_s * torch.poisson(torch.ones_like(rates_s))
        k_s = torch.poisson(rates_s.clamp(min=0.0))
        n_hh = k_s.sum(dim=1).long()
        n_tot = n_tot + n_hh
        proj_s = self._splitk_matmul(k_s, self.sig_emb)
        if self.has_shape:
            d = self.embed_dim
            sum_emb = sum_emb + proj_s[:, :d] + d_jes.unsqueeze(1) * proj_s[:, d : 2 * d] + d_tes.unsqueeze(1) * proj_s[:, 2 * d :]
        else:
            sum_emb = sum_emb + proj_s

        t_bar = sum_emb / n_tot.clamp(min=1).unsqueeze(-1).float()
        return theta_t, t_bar, n_tot, n_hh

    @torch.no_grad()
    def sample_datasets(
        self,
        prior: UniformPrior2D,
        n_datasets: int,
        rng: np.random.Generator,
        fixed_thetas: np.ndarray | None = None,
        mc_bootstrap: bool = False,
        batch_size: int = 256,
    ) -> dict[str, np.ndarray]:
        """Draw ``n_datasets`` datasets in chunks of ``batch_size``.

        Returns numpy arrays ``{"theta": (n, 2) float32, "T_bar": (n, l) float32, "N": (n,) int64,
        "N_hh": (n,) int64}``.
        """
        if fixed_thetas is not None:
            n_datasets = int(len(fixed_thetas))
        th_list, tb_list, n_list, nhh_list = [], [], [], []
        for s in range(0, n_datasets, batch_size):
            e = min(s + batch_size, n_datasets)
            ft = fixed_thetas[s:e] if fixed_thetas is not None else None
            th, tb, nt, nh = self.sample_batch(
                e - s, prior, rng, mc_bootstrap=mc_bootstrap, fixed_thetas=ft
            )
            th_list.append(th.cpu().numpy())
            tb_list.append(tb.cpu().numpy())
            n_list.append(nt.cpu().numpy())
            nhh_list.append(nh.cpu().numpy())
        return {
            "theta": np.concatenate(th_list, axis=0).astype(np.float32),
            "T_bar": np.concatenate(tb_list, axis=0).astype(np.float32),
            "N": np.concatenate(n_list, axis=0).astype(np.int64),
            "N_hh": np.concatenate(nhh_list, axis=0).astype(np.int64),
        }
