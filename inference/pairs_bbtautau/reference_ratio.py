"""Reference per-event density-ratio estimators: a calibrated multiclass classifier ensemble.

This is the per-event baseline that PAIRS is compared against. It estimates, at a single event x,

    s(x; kl)  = sum_j c_j(kl) W_j f_j(x)        expected HH event density at mu = 1
    b(x; psi) = sum_p psi_p B_p b_p(x)           expected background event density
    ln s/b(x; kl, psi)  and  ln(1 + mu s/b)(x; kl, psi),

where f_j (j = kl 1, 0, 2) are the normalised HH densities of the three weight columns, W_j their
yields (K-factor included), c_j(kl) the quadratic Lagrange coefficients of
``physics.hh_reweight_coefficients``, b_p and B_p the normalised density and yield of background p,
and psi_p a rate multiplier. ln(1 + mu s/b) is the per-event term of the extended likelihood ratio
ln L(mu, kl, psi) / L(0, kl, psi) = -mu S(kl) + sum_i ln(1 + mu s/b(x_i)).

Method
------
One classifier with C = 3 + n_bkg classes {HH@kl=1, HH@kl=0, HH@kl=2, top, DYbb, ZH, higgs} is
trained with equal class priors. Every class is drawn from its own normalised density:
background p ~ b_p (MC weights), and the three HH classes share HH events drawn from the equal
mixture (1/3) sum_j f_j with soft labels q_ij = (w_ij/W_j) / sum_k (w_ik/W_k). The cross-entropy
minimiser is then p(c | x) = f_c(x) / sum_c' f_c'(x), so every log-density ratio is a logit
difference: ln f_c/f_c' = logf_c - logf_c'. The HH soft labels make the kl basis exact without
splitting the HH sample.

``n_members`` independently seeded networks are averaged in log-probability (geometric mean of
densities), then a post-hoc calibration map z = A logp + b (``temp_bias``: A = I/T; ``matrix``:
full A) is fitted by weighted cross-entropy on a held-out split. Calibration and closure tests
are in ``run_reference_ratio.py`` and ``tests/test_reference_ratio.py``; see
``inference/REFERENCE_RATIO.md``.

Splits: members train on ``train_s1`` (as PAIRS Stage 1) with early stopping on ``val``; the
calibration is fitted on ``train_s3`` (the split the binned fit builds its templates from); all
checks use ``test``.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig
from .data import EventBatch, FeatureStats, SplitDataset, SplitProcessPool
from .models import PerEventEmbedder
from .physics import EventSource, ShapePrior, hh_reweight_coefficients

HH_BASIS: tuple[str, str, str] = ("HH_kl1", "HH_kl0", "HH_kl2")


# ----------------------------------------------------------------------------------------------------
# Network and class targets
# ----------------------------------------------------------------------------------------------------


class MulticlassRatioNet(nn.Module):
    """``PerEventEmbedder`` + linear head with one logit per class."""

    def __init__(self, jet_feat_dim: int, evt_feat_dim: int, cfg: ModelConfig, n_classes: int) -> None:
        super().__init__()
        self.embedder = PerEventEmbedder(jet_feat_dim, evt_feat_dim, cfg)
        self.head = nn.Linear(cfg.embed_dim, n_classes)

    def forward(self, jet_feats: torch.Tensor, jet_mask: torch.Tensor, evt_feats: torch.Tensor) -> torch.Tensor:
        return self.head(self.embedder(jet_feats, jet_mask, evt_feats))


def class_names(split: SplitDataset) -> tuple[str, ...]:
    """Class order: the three HH basis columns, then the backgrounds in split order."""
    return HH_BASIS + tuple(split.backgrounds)


def class_yields(split: SplitDataset, hh_k_factor: float) -> tuple[np.ndarray, dict[str, float]]:
    """(HH basis yields W_j (3,) with the K-factor, background yields B_p) for ``split``."""
    w_hh = split.processes[split.signal].weights.astype(np.float64) * float(hh_k_factor)
    bkg = {b: float(split.processes[b].weights[:, 0].astype(np.float64).sum()) for b in split.backgrounds}
    return w_hh.sum(axis=0), bkg


def _hh_mixture(weights_3col: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """HH equal-mixture weights m_i = sum_j w_ij/W_j (sum 3) and soft labels q_ij = (w_ij/W_j)/m_i."""
    w = np.asarray(weights_3col, dtype=np.float64)
    if np.any(w < 0):
        raise ValueError("HH basis weights must be non-negative")
    wn = w / w.sum(axis=0, keepdims=True)
    m = wn.sum(axis=1)
    q = wn / np.maximum(m, 1e-300)[:, None]
    return m, q


def pool_targets(split: SplitDataset) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per pool: (u (n,), Y (n, C)) such that sum_i u_i Y_ic is the equal-prior class-c mass (1/C each).

    The weighted cross-entropy -sum_i u_i sum_c Y_ic ln p(c|x_i) over all pools is the full-sample
    version of the training loss; it is what the calibration minimises.
    """
    classes = class_names(split)
    n_c = len(classes)
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    m, q = _hh_mixture(split.processes[split.signal].weights)
    y = np.zeros((len(m), n_c), dtype=np.float64)
    y[:, :3] = q
    out[split.signal] = (m / n_c, y)
    for k, b in enumerate(split.backgrounds):
        w = split.processes[b].weights[:, 0].astype(np.float64)
        y = np.zeros((len(w), n_c), dtype=np.float64)
        y[:, 3 + k] = 1.0
        out[b] = (w / w.sum() / n_c, y)
    return out


class ClassBatcher:
    """Draws equal-prior class batches from a split: n per background class, 3n HH events with soft labels.

    Events come from an ``EventSource`` (the split's featurizer; with ``augment`` every event gets the
    exact random phi-rotation / eta-flip).
    """

    def __init__(
        self, split: SplitDataset, augment: bool = False, featurizer: FeatureStats | None = None,
        shape_prior: ShapePrior | None = None,
    ) -> None:
        self.split = split
        self.source = EventSource(split, featurizer=featurizer, augment=augment, shape_prior=shape_prior)
        self.classes = class_names(split)
        m, q = _hh_mixture(split.processes[split.signal].weights)
        self._hh_w = m
        self._hh_soft = q.astype(np.float32)

    def draw(self, n_per_class: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Returns numpy (jet_feats, jet_mask, evt_feats, targets (B, C) float32), B = C * n_per_class."""
        n_c = len(self.classes)
        jf, jm, ef, ys = [], [], [], []
        a, b_, c, idx = self.source.draw(self.split.signal, 3 * n_per_class, rng, weights=self._hh_w)
        jf.append(a), jm.append(b_), ef.append(c)
        y = np.zeros((len(idx), n_c), dtype=np.float32)
        y[:, :3] = self._hh_soft[idx]
        ys.append(y)
        for k, b in enumerate(self.split.backgrounds):
            a, b_, c, idx = self.source.draw(b, n_per_class, rng)
            jf.append(a), jm.append(b_), ef.append(c)
            y = np.zeros((len(idx), n_c), dtype=np.float32)
            y[:, 3 + k] = 1.0
            ys.append(y)
        return np.concatenate(jf), np.concatenate(jm), np.concatenate(ef), np.concatenate(ys)


def soft_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Mean over the batch of -sum_c y_c log_softmax(logits)_c."""
    return -(targets * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()


# ----------------------------------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------------------------------


def train_ratio_member(
    train_split: SplitDataset,
    val_split: SplitDataset,
    cfg: ModelConfig,
    device: torch.device,
    *,
    epochs: int = 60,
    batches_per_epoch: int = 200,
    batch_size: int = 1050,
    lr: float = 5e-4,
    weight_decay: float = 5e-4,
    warmup_frac: float = 0.03,
    patience: int = 12,
    n_val_per_class: int = 8192,
    seed: int = 0,
    max_seconds: float | None = None,
    augment: bool = False,
    shape_prior: ShapePrior | None = None,
    log: Callable[[str], None] | None = None,
) -> tuple[MulticlassRatioNet, dict]:
    """Train one ensemble member; returns the best-validation network and its loss history.

    AdamW, linear warmup then cosine decay to lr/50, gradient clipping at 1, early stopping when the
    validation cross-entropy (a fixed equal-prior draw of ``n_val_per_class`` events per class) has
    not improved for ``patience`` epochs. ``augment`` applies the exact phi-rotation / eta-flip
    (``EventFeaturizer.augment``) to every training event; ``shape_prior`` gives every training event
    a fresh JES/TES/JER shift from the prior (pass a ``shape_marginal_split`` as ``val_split`` then).
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tb, vb = ClassBatcher(train_split, augment=augment, shape_prior=shape_prior), ClassBatcher(val_split)
    n_c = len(tb.classes)
    n_per = max(batch_size // n_c, 1)
    net = MulticlassRatioNet(tb.source.jet_dim, tb.source.evt_dim, cfg, n_c).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    total = max(epochs * batches_per_epoch, 1)
    warm = max(int(warmup_frac * total), 1)

    def lr_lambda(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        t = (step - warm) / max(total - warm, 1)
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(t, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    val = [torch.from_numpy(a) for a in vb.draw(n_val_per_class, np.random.default_rng(seed + 10_000))]

    def val_loss() -> float:
        net.eval()
        tot, n = 0.0, len(val[0])
        with torch.no_grad():
            for s in range(0, n, 8192):
                jf, jm, ef, y = (t[s : s + 8192].to(device) for t in val)
                tot += float(soft_cross_entropy(net(jf, jm, ef), y).item()) * len(y)
        return tot / n

    hist: dict[str, list[float]] = {"train": [], "val": []}
    best, best_state, bad = float("inf"), None, 0
    t0 = time.time()
    for ep in range(epochs):
        net.train()
        run = 0.0
        for _ in range(batches_per_epoch):
            jf, jm, ef, y = (torch.from_numpy(a).to(device) for a in tb.draw(n_per, rng))
            loss = soft_cross_entropy(net(jf, jm, ef), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            run += float(loss.item())
        v = val_loss()
        hist["train"].append(run / batches_per_epoch)
        hist["val"].append(v)
        if v < best - 1e-5:
            best, bad = v, 0
            best_state = {k: t.detach().cpu().clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
        if log is not None:
            log(f"  epoch {ep + 1:3d}: train {hist['train'][-1]:.5f} val {v:.5f} best {best:.5f} ({time.time() - t0:.0f}s)")
        if bad >= patience or (max_seconds is not None and time.time() - t0 > max_seconds):
            break
    if best_state is not None:
        net.load_state_dict(best_state)
    hist["best_val"] = best  # type: ignore[assignment]
    hist["epochs_run"] = len(hist["val"])  # type: ignore[assignment]
    return net, hist


# ----------------------------------------------------------------------------------------------------
# Calibration
# ----------------------------------------------------------------------------------------------------


@dataclass
class Calibration:
    """Affine map of ensemble log-probabilities, z = logp @ A.T + b, followed by log_softmax."""

    mode: str  # "none" | "temp_bias" | "matrix"
    A: np.ndarray
    b: np.ndarray

    @classmethod
    def identity(cls, n_classes: int) -> "Calibration":
        return cls("none", np.eye(n_classes), np.zeros(n_classes))

    def apply(self, logp: np.ndarray) -> np.ndarray:
        z = np.asarray(logp, dtype=np.float64) @ self.A.T + self.b
        return z - _logsumexp(z, axis=-1)[..., None]


def weighted_cross_entropy(logf: np.ndarray, y: np.ndarray, u: np.ndarray) -> float:
    """-sum_i u_i sum_c y_ic logf_ic / sum_i u_i for normalised log-probabilities ``logf``."""
    return float(-(u[:, None] * y * logf).sum() / u.sum())


def fit_calibration(logp: np.ndarray, y: np.ndarray, u: np.ndarray, mode: str = "temp_bias", l2: float = 1e-6) -> Calibration:
    """Fit the calibration map by minimising the weighted cross-entropy (float64 L-BFGS on CPU).

    ``temp_bias`` has 1 + (C - 1) parameters (the bias of class 0 is fixed: log_softmax is invariant
    to a common shift); ``matrix`` has C^2 + C - 1, with a tiny L2 pull towards the identity to fix the
    remaining gauge directions.
    """
    n_c = logp.shape[1]
    if mode == "none":
        return Calibration.identity(n_c)
    lp = torch.as_tensor(np.asarray(logp, dtype=np.float64))
    yt = torch.as_tensor(np.asarray(y, dtype=np.float64))
    ut = torch.as_tensor(np.asarray(u, dtype=np.float64) / np.sum(u))
    eye = torch.eye(n_c, dtype=torch.float64)
    b_rest = torch.zeros(n_c - 1, dtype=torch.float64, requires_grad=True)
    if mode == "temp_bias":
        log_inv_t = torch.zeros((), dtype=torch.float64, requires_grad=True)
        params = [log_inv_t, b_rest]
        A_of = lambda: torch.exp(log_inv_t) * eye  # noqa: E731
    elif mode == "matrix":
        dA = torch.zeros(n_c, n_c, dtype=torch.float64, requires_grad=True)
        params = [dA, b_rest]
        A_of = lambda: eye + dA  # noqa: E731
    else:
        raise ValueError(f"unknown calibration mode {mode!r}")

    def b_of() -> torch.Tensor:
        return torch.cat([torch.zeros(1, dtype=torch.float64), b_rest])

    opt = torch.optim.LBFGS(params, lr=1.0, max_iter=500, tolerance_grad=1e-10, tolerance_change=1e-12, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        z = lp @ A_of().T + b_of()
        loss = -(ut[:, None] * yt * F.log_softmax(z, dim=-1)).sum()
        loss = loss + l2 * (((A_of() - eye) ** 2).sum() + (b_rest**2).sum())
        loss.backward()
        return loss

    for _ in range(3):
        opt.step(closure)
    with torch.no_grad():
        return Calibration(mode, A_of().numpy().copy(), b_of().numpy().copy())


# ----------------------------------------------------------------------------------------------------
# Estimators
# ----------------------------------------------------------------------------------------------------


def _logsumexp(a: np.ndarray, axis: int = -1) -> np.ndarray:
    mx = np.max(a, axis=axis, keepdims=True)
    mx = np.where(np.isfinite(mx), mx, 0.0)
    return np.squeeze(mx, axis=axis) + np.log(np.sum(np.exp(a - mx), axis=axis))


@dataclass
class RatioEstimator:
    """Turns calibrated per-class log-probabilities ``logf`` (n, C) into s, b and s/b estimates.

    ``logf_c = ln f_c(x) - ln sum_c' f_c'(x)``; only differences between classes enter.
    """

    classes: tuple[str, ...]
    hh_yields: np.ndarray  # (3,) W_j, K-factor included
    bkg_yields: dict[str, float]  # B_p, in class order
    kl_prior: tuple[float, float] | None = None  # uniform kl prior range, for kl="prior"
    log_sigmas: dict[str, float] | None = None  # log-normal rate-nuisance widths, for psi="prior"

    @property
    def backgrounds(self) -> tuple[str, ...]:
        return self.classes[3:]

    def _psi_vec(self, psi: dict[str, float] | str | None) -> np.ndarray:
        """Rate multipliers in background order; ``"prior"`` gives the prior means E[psi_p] = exp(sigma_p^2/2)."""
        if isinstance(psi, str):
            if psi != "prior" or self.log_sigmas is None:
                raise ValueError("psi must be a dict, None, or 'prior' (needs log_sigmas)")
            return np.array([math.exp(0.5 * float(self.log_sigmas.get(b, 0.0)) ** 2) for b in self.backgrounds])
        psi = psi or {}
        return np.array([float(psi.get(b, 1.0)) for b in self.backgrounds])

    def kl_coefficients(self, kl: float | str) -> np.ndarray:
        """(c_kl1, c_kl0, c_kl2) at ``kl``; ``"prior"`` averages them over the uniform kl prior.

        Averaging the coefficients averages s(x; kl) over the prior (s is linear in them), i.e. the
        prior-marginal signal density at mu = 1.
        """
        if isinstance(kl, str):
            if kl != "prior" or self.kl_prior is None:
                raise ValueError("kl must be a number or 'prior' (needs kl_prior)")
            lo, hi = self.kl_prior
            # c_j is quadratic in kl, so Simpson's rule on [lo, hi] is exact
            c = [np.array(hh_reweight_coefficients(k), dtype=np.float64) for k in (lo, 0.5 * (lo + hi), hi)]
            return (c[0] + 4.0 * c[1] + c[2]) / 6.0
        return np.array(hh_reweight_coefficients(kl), dtype=np.float64)

    def signal_yield(self, kl: float | str) -> float:
        """S(kl) = sum_j c_j(kl) W_j: expected HH events at mu = 1 (``"prior"``: prior mean)."""
        return float(np.dot(self.kl_coefficients(kl), self.hh_yields))

    def background_yield(self, psi: dict[str, float] | str | None = None) -> float:
        """B(psi) = sum_p psi_p B_p."""
        return float(np.dot(self._psi_vec(psi), [self.bkg_yields[b] for b in self.backgrounds]))

    def log_s(self, logf: np.ndarray, kl: float | str = 1.0) -> np.ndarray:
        """ln s(x; kl) (up to the common per-event constant of ``logf``); s = sum_j c_j(kl) W_j f_j.

        c_j(kl) can be negative; the sum is floored at 1e-9 of sum_j |c_j| W_j f_j (only reached where
        the estimated basis densities make s numerically negative).
        """
        coef = self.kl_coefficients(kl) * self.hh_yields
        lf = np.asarray(logf, dtype=np.float64)[..., :3]
        mx = lf.max(axis=-1, keepdims=True)
        e = np.exp(lf - mx)
        val = e @ coef
        floor = 1e-9 * (e @ np.abs(coef))
        return mx[..., 0] + np.log(np.maximum(val, floor))

    def log_b(self, logf: np.ndarray, psi: dict[str, float] | str | None = None) -> np.ndarray:
        """ln b(x; psi) (same per-event constant as ``log_s``); b = sum_p psi_p B_p b_p."""
        lw = np.log(self._psi_vec(psi) * np.array([self.bkg_yields[b] for b in self.backgrounds]))
        return _logsumexp(np.asarray(logf, dtype=np.float64)[..., 3:] + lw, axis=-1)

    def log_s_over_b(self, logf: np.ndarray, kl: float | str = 1.0, psi: dict[str, float] | str | None = None) -> np.ndarray:
        """ln s/b(x; kl, psi): ratio of expected HH (mu = 1) to background event densities."""
        return self.log_s(logf, kl) - self.log_b(logf, psi)

    def log1p_mu_s_over_b(
        self, logf: np.ndarray, mu: float = 1.0, kl: float | str = 1.0, psi: dict[str, float] | str | None = None
    ) -> np.ndarray:
        """ln(1 + mu s/b)(x; kl, psi), computed stably as softplus(ln mu + ln s/b)."""
        if mu <= 0:
            return np.zeros(np.shape(logf)[:-1])
        return np.logaddexp(0.0, math.log(mu) + self.log_s_over_b(logf, kl, psi))

    def log_ps_over_pb(self, logf: np.ndarray, kl: float | str = 1.0, psi: dict[str, float] | str | None = None) -> np.ndarray:
        """ln p_s/p_b (normalised densities) = ln s/b - ln S(kl)/B(psi)."""
        return self.log_s_over_b(logf, kl, psi) - math.log(self.signal_yield(kl) / self.background_yield(psi))

    def log_class_over_bkg(self, logf: np.ndarray, psi: dict[str, float] | str | None = None) -> np.ndarray:
        """(n, C): ln [Y_c f_c(x) / b(x; psi)] with Y_c the class yield (W_j for HH basis, B_p for backgrounds)."""
        y = np.concatenate([self.hh_yields, [self.bkg_yields[b] for b in self.backgrounds]])
        lf = np.asarray(logf, dtype=np.float64)
        return lf + np.log(y) - self.log_b(lf, psi)[..., None]


# ----------------------------------------------------------------------------------------------------
# Ensemble container
# ----------------------------------------------------------------------------------------------------


@dataclass
class ReferenceRatioEnsemble:
    """Calibrated multiclass ensemble with ``RatioEstimator`` methods; save/load as one ``.pt`` file."""

    cfg: ModelConfig
    jet_feat_dim: int
    evt_feat_dim: int
    estimator: RatioEstimator
    members: list[MulticlassRatioNet]
    calibration: Calibration
    meta: dict = field(default_factory=dict)
    stats: FeatureStats | None = None  # input standardisation the members were trained with

    @property
    def classes(self) -> tuple[str, ...]:
        return self.estimator.classes

    @property
    def input_mode(self) -> str:
        return self.stats.mode if self.stats is not None else "legacy"

    def pool_features(self, pool: SplitProcessPool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(jet_feats, jet_mask, evt_feats) for ``pool`` with this ensemble's own featurizer.

        The pool's cached features are used when they were built with an identical featurizer,
        otherwise they are rebuilt from the pool's raw events (``EventFeaturizer.pool_inputs``), so
        the ensemble can score splits built in any input mode. Without stored stats (old
        checkpoints) the pool's features are used as-is after a dimension check.
        """
        if self.stats is not None and (pool.invariants is not None or self.stats.same_as(pool.featurizer)):
            return self.stats.pool_inputs(pool)
        self._check_dims(pool.jet_features, pool.evt_features)
        return pool.jet_features, pool.jet_mask, pool.evt_features

    def _check_dims(self, jet_feats: np.ndarray, evt_feats: np.ndarray) -> None:
        if jet_feats.shape[-1] != self.jet_feat_dim or evt_feats.shape[-1] != self.evt_feat_dim:
            raise ValueError(
                f"features ({jet_feats.shape[-1]}, {evt_feats.shape[-1]}) do not match the ensemble's "
                f"{self.input_mode!r} inputs ({self.jet_feat_dim}, {self.evt_feat_dim}); score pools with "
                "pool_features / score_pool instead"
            )

    def log_f_events(self, events: EventBatch, device: torch.device) -> np.ndarray:
        """Calibrated (n, C) log-probabilities for raw events (e.g. shape-shifted ``EventBatch``)."""
        if self.stats is None:
            raise ValueError("this ensemble has no stored featurizer; it can only score pre-built features")
        jf, jm, ef = self.stats(events)
        return self.combine(self.member_log_probs(jf, jm, ef, device))

    def log_f_pool(self, pool: SplitProcessPool, device: torch.device) -> np.ndarray:
        """Calibrated (n, C) log-probabilities for one process pool (any input mode, see ``pool_features``)."""
        return self.combine(self.member_log_probs(*self.pool_features(pool), device))

    @torch.no_grad()
    def member_log_probs(
        self, jet_feats: np.ndarray, jet_mask: np.ndarray, evt_feats: np.ndarray, device: torch.device, batch_size: int = 4096
    ) -> np.ndarray:
        """(K, n, C) float32: each member's uncalibrated log_softmax output."""
        self._check_dims(jet_feats, evt_feats)
        n = jet_feats.shape[0]
        out = np.empty((len(self.members), n, len(self.classes)), dtype=np.float32)
        for k, net in enumerate(self.members):
            net.to(device).eval()
            for s in range(0, n, batch_size):
                e = min(s + batch_size, n)
                z = net(
                    torch.from_numpy(jet_feats[s:e]).to(device),
                    torch.from_numpy(jet_mask[s:e]).to(device),
                    torch.from_numpy(evt_feats[s:e]).to(device),
                )
                out[k, s:e] = F.log_softmax(z.float(), dim=-1).cpu().numpy()
        return out

    def combine(self, member_logp: np.ndarray, calibrated: bool = True) -> np.ndarray:
        """Ensemble (n, C) float64 log-probabilities: member average of log_softmax, then the calibration."""
        lp = np.asarray(member_logp, dtype=np.float64).mean(axis=0)
        cal = self.calibration if calibrated else Calibration.identity(len(self.classes))
        return cal.apply(lp)

    def log_f(self, jet_feats: np.ndarray, jet_mask: np.ndarray, evt_feats: np.ndarray, device: torch.device) -> np.ndarray:
        """Calibrated ensemble per-class log-probabilities (n, C) float64; input to the ``estimator`` methods."""
        return self.combine(self.member_log_probs(jet_feats, jet_mask, evt_feats, device))

    def score_split(self, split: SplitDataset, device: torch.device) -> dict[str, np.ndarray]:
        """Per-pool member log-probabilities (K, n, C) for every process in ``split``."""
        return {p: self.member_log_probs(*self.pool_features(pool), device) for p, pool in split.processes.items()}

    def scorer(self, kl: float | str = 1.0, psi: dict[str, float] | str | None = None) -> "ReferenceScorer":
        """Drop-in replacement for ``NominalClassifier``: ``score_arrays`` returns ln p_s/p_b at (kl, psi)."""
        return ReferenceScorer(self, kl, psi)

    def save(self, path: Path) -> None:
        torch.save(
            {
                "cfg": asdict(self.cfg),
                "jet_feat_dim": self.jet_feat_dim,
                "evt_feat_dim": self.evt_feat_dim,
                "classes": list(self.estimator.classes),
                "hh_yields": self.estimator.hh_yields.tolist(),
                "bkg_yields": dict(self.estimator.bkg_yields),
                "kl_prior": None if self.estimator.kl_prior is None else list(self.estimator.kl_prior),
                "log_sigmas": None if self.estimator.log_sigmas is None else dict(self.estimator.log_sigmas),
                "stats": None if self.stats is None else self.stats.to_dict(),
                "members": [{k: v.cpu() for k, v in m.state_dict().items()} for m in self.members],
                "calibration": {"mode": self.calibration.mode, "A": self.calibration.A.tolist(), "b": self.calibration.b.tolist()},
                "meta": self.meta,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path, device: torch.device | str = "cpu") -> "ReferenceRatioEnsemble":
        d = torch.load(path, map_location="cpu", weights_only=False)
        cfg = ModelConfig(**d["cfg"])
        classes = tuple(d["classes"])
        members = []
        for sd in d["members"]:
            net = MulticlassRatioNet(d["jet_feat_dim"], d["evt_feat_dim"], cfg, len(classes))
            net.load_state_dict(sd)
            members.append(net.to(device).eval())
        c = d["calibration"]
        return cls(
            cfg=cfg,
            jet_feat_dim=d["jet_feat_dim"],
            evt_feat_dim=d["evt_feat_dim"],
            estimator=RatioEstimator(
                classes,
                np.asarray(d["hh_yields"], dtype=np.float64),
                dict(d["bkg_yields"]),
                kl_prior=None if d.get("kl_prior") is None else tuple(d["kl_prior"]),
                log_sigmas=d.get("log_sigmas"),
            ),
            members=members,
            calibration=Calibration(c["mode"], np.asarray(c["A"]), np.asarray(c["b"])),
            meta=d.get("meta", {}),
            stats=None if d.get("stats") is None else FeatureStats.from_dict(d["stats"]),
        )


class ReferenceScorer:
    """Classifier-scorer interface (as ``NominalClassifier``): ln p_s/p_b at fixed (kl, psi).

    Prefer ``score_pool`` / ``score_events``, which featurise with the ensemble's own featurizer;
    ``score_arrays`` takes pre-built features and they must be in the ensemble's input mode.
    """

    def __init__(self, ens: ReferenceRatioEnsemble, kl: float | str = 1.0, psi: dict[str, float] | str | None = None) -> None:
        self.ens, self.kl, self.psi = ens, kl, psi

    def score_arrays(
        self, jet_feats: np.ndarray, jet_mask: np.ndarray, evt_feats: np.ndarray, device: torch.device, batch_size: int = 4096
    ) -> np.ndarray:
        logf = self.ens.combine(self.ens.member_log_probs(jet_feats, jet_mask, evt_feats, device, batch_size))
        return self.ens.estimator.log_ps_over_pb(logf, self.kl, self.psi).astype(np.float32)

    @property
    def featurizer(self) -> FeatureStats | None:
        return self.ens.stats

    def score_pool(self, pool: SplitProcessPool, device: torch.device) -> np.ndarray:
        """ln p_s/p_b for one process pool, featurised in the ensemble's own input mode."""
        logf = self.ens.log_f_pool(pool, device)
        return self.ens.estimator.log_ps_over_pb(logf, self.kl, self.psi).astype(np.float32)

    def score_events(self, events: EventBatch, device: torch.device) -> np.ndarray:
        """ln p_s/p_b for raw events (e.g. JES/TES-shifted), featurised with the ensemble's featurizer."""
        logf = self.ens.log_f_events(events, device)
        return self.ens.estimator.log_ps_over_pb(logf, self.kl, self.psi).astype(np.float32)


class ReferenceRatioImportanceSampler:
    """Stage 1 per-event importance scores from a reference ensemble (``physics.EventImportanceSampler``).

    score(x) = p_s/p_b(x) (``score="ratio"``) or p_s/(p_s + p_b)(x) (``"posterior"``), with p_s the HH
    density at ``kl`` and p_b the background density at rate multipliers ``psi``; the defaults
    ("prior", "prior") average both over the ensemble's kl and rate priors, matching Stage 1 training
    over the prior. ``ProcessSampler`` mixes the score-tilted proposal p * score with the nominal p
    (fraction ``is_mix``): with ``ratio`` the tilted part draws background events with the signal-like
    density p_b * p_s/p_b = p_s on the background MC. Scores share one global scale (|w|-weighted mean 1
    over all background events), so they compare across pools, as ``ProcessSampler(is_mode="split")``
    needs; the per-process ``"within"`` proposal is invariant to it.
    """

    def __init__(self, ensemble: "ReferenceRatioEnsemble", device: torch.device | str,
                 kl: float | str = "prior", psi: dict[str, float] | str | None = "prior", score: str = "ratio") -> None:
        if score not in ("ratio", "posterior"):
            raise ValueError(f"score must be 'ratio' or 'posterior', got {score!r}")
        self.ensemble, self.device, self.kl, self.psi, self.score = ensemble, device, kl, psi, score

    @classmethod
    def load(cls, path: Path, device: torch.device | str, **kw: Any) -> "ReferenceRatioImportanceSampler":
        return cls(ReferenceRatioEnsemble.load(path, device), device, **kw)

    def log_ratio_split(self, split: SplitDataset) -> dict[str, np.ndarray]:
        """Per-pool ln p_s/p_b."""
        est = self.ensemble.estimator
        return {p: est.log_ps_over_pb(self.ensemble.log_f_pool(pool, self.device), self.kl, self.psi)
                for p, pool in split.processes.items()}

    def score_split(self, split: SplitDataset) -> dict[str, np.ndarray]:
        lrs = self.log_ratio_split(split)
        top = max(float(v.max()) for v in lrs.values() if len(v))
        sc = {p: (np.exp(lr - top) if self.score == "ratio" else np.exp(-np.logaddexp(0.0, -lr))) for p, lr in lrs.items()}
        # one global scale (|w|-weighted mean 1 over the background events), so scores compare across pools
        num = den = 0.0
        for p in split.backgrounds:
            w = np.abs(split.processes[p].weights).max(axis=1)
            num, den = num + float(w @ sc[p]), den + float(w.sum())
        m = num / max(den, 1e-300)
        return {p: (v / m if m > 0 else np.ones_like(v)) for p, v in sc.items()}


# ----------------------------------------------------------------------------------------------------
# Closure diagnostics
# ----------------------------------------------------------------------------------------------------


def merge_edges_for_mc_stat(
    v_den: np.ndarray, w_den_r: np.ndarray, edges: np.ndarray, max_rel_err: float | None = 0.2
) -> np.ndarray:
    """Merge adjacent bins of ``edges`` so every bin's reweighted-denominator prediction P is supported by MC.

    Bins are merged from the top down until sqrt(sum (w r)^2) <= max_rel_err * sum (w r) in each; a
    left-over unsupported group at the bottom joins the lowest closed bin. ``None`` returns ``edges``.
    """
    edges = np.asarray(edges, dtype=np.float64)
    if max_rel_err is None:
        return edges
    p = np.histogram(v_den, bins=edges, weights=w_den_r)[0]
    p2 = np.histogram(v_den, bins=edges, weights=np.asarray(w_den_r) ** 2)[0]
    keep = [len(edges) - 1]  # indices of retained edges, top first
    acc, acc2 = 0.0, 0.0
    for i in range(len(p) - 1, -1, -1):
        acc, acc2 = acc + float(p[i]), acc2 + float(p2[i])
        if acc > 0 and np.sqrt(acc2) <= max_rel_err * acc:
            keep.append(i)
            acc = acc2 = 0.0
    if keep[-1] != 0:  # unsupported remainder at the bottom: absorb into the lowest closed bin
        if len(keep) > 1:
            keep[-1] = 0
        else:
            keep.append(0)
    return edges[np.array(sorted(keep))]


def closure_table(
    v_num: np.ndarray, w_num: np.ndarray, v_den: np.ndarray, w_den_r: np.ndarray, edges: np.ndarray
) -> dict[str, np.ndarray]:
    """Binned ratio closure: N_k = sum_{num in k} w vs P_k = sum_{den in k} w r_hat.

    With r_hat the estimated (yield-normalised) num/den density ratio and v any variable computed on
    each event, a calibrated r_hat gives N_k = P_k in every bin (up to MC fluctuations). Returns N, P,
    their MC variances, and R = N/P with its error (independent num and den samples).
    """
    n, _ = np.histogram(v_num, bins=edges, weights=w_num)
    n2, _ = np.histogram(v_num, bins=edges, weights=np.asarray(w_num) ** 2)
    p, _ = np.histogram(v_den, bins=edges, weights=w_den_r)
    p2, _ = np.histogram(v_den, bins=edges, weights=np.asarray(w_den_r) ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = n / p
        r_err = np.abs(r) * np.sqrt(n2 / np.maximum(n, 1e-300) ** 2 + p2 / np.maximum(p, 1e-300) ** 2)
    return {"N": n, "N_var": n2, "P": p, "P_var": p2, "R": r, "R_err": r_err}


def linear_statistic_z(g_sig: np.ndarray, w_sig: np.ndarray, g_bkg: np.ndarray, w_bkg: np.ndarray) -> float:
    """Gaussian-limit median Z of the linear set statistic t = sum_i g(x_i): int s g / sqrt(int b g^2).

    (mean shift under s+b over the standard deviation under b of a compound-Poisson sum; the optimum
    g = s/b gives sqrt(int s^2/b)).
    """
    return float(np.dot(w_sig, g_sig) / math.sqrt(max(float(np.dot(w_bkg, g_bkg**2)), 1e-300)))
