"""Network inputs: the single path from raw MC events to standardised features.

Everything that feeds events to a network goes through here:

* ``EventBatch``: the raw description of n selected events -- jets (btag, ctag, tautag, px, py, pz),
  truncated to ``max_jets`` in pT order, their mask, and the 16 event invariants computed at selection
  time from the full (untruncated) jet list (``compute_event_invariants``). ``EventBatch.shifted``
  applies JES / TES / JER to the jet momenta and recomputes the invariants and the 2b+2tau selection.
* ``EventFeaturizer`` (``FeatureStats`` is an alias, for checkpoints): input mode, standardisation fit
  on training events, ``__call__`` (EventBatch -> (jet_feats, jet_mask, evt_feats)), the exact
  phi-rotation / eta-flip ``augment`` and ``pool_inputs`` (cached pool features when they were built
  with this featurizer, otherwise rebuilt from the pool's raw events).

Input modes (``FEATURE_MODES``):
  * ``p3`` (default for new runs): per jet the tag bits and (px, py, pz), whitened so that the
    symmetries stay linear (no shift; px and py share one RMS scale, pz its own); per event only
    (m_bbtt, m_bb, m_tt) in GeV, standardised.
  * ``legacy``: per jet btag, ctag, tautag, log(pT/50), eta, cos(phi), sin(phi), log(|p|/50),
    px/100, py/100, pz/100; per event the 16 invariants (``EVENT_FEATURE_NAMES``); per-column mean/std.
Tag columns are never shifted or scaled. Masked (padding) jets are exactly zero in both modes.

Detector response (optional, ``DetectorResponse``): the MC jets are particle level. With
``DataConfig.detector_smearing`` every jet's visible 3-momentum is scaled once by a fixed Gaussian
response, 1 + sigma(pT) z, sigma/pT = N/pT (+) S/sqrt(pT) (+) C with separate jet and tau-jet
parameters, directions and tags unchanged, the invariants recomputed. It is drawn once per event
(seeded by the response seed and the process name) before splitting, so every split, cached feature
and nuisance shift sees the same reconstructed-level event. The featurizer records the response
(``EventFeaturizer.response``) and refuses to rebuild features from pools made with another one.
It is not a nuisance: JES / TES / JER (``EventBatch.shifted``) are applied on top, if at all.
Limitations: the pT > 20 GeV jet threshold is not re-applied (jets below it at particle level were
never stored, so migration into the selection cannot be modelled either), and tags are unchanged.

Exactness: for unshifted events the features rebuilt from an ``EventBatch`` equal the cached pool
features (tested). After a shape shift the invariants are recomputed from the stored, truncated
jets: n_jets is kept from the selection (shifts do not change it), H_T misses jets beyond
``max_jets`` (legacy only), and the 20 of 2.2M events whose b- or tau-jet was truncated fail the
re-selection (they are dropped with zero acceptance).
"""

from __future__ import annotations

import zlib
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from .data import SplitProcessPool


JET_FEATURE_NAMES = (
    "btagged",
    "ctagged",
    "tautagged",
    "log_pt",
    "eta",
    "cos_phi",
    "sin_phi",
    "log_p",
    "px_scaled",
    "py_scaled",
    "pz_scaled",
)

EVENT_FEATURE_NAMES = (
    "log_m_bbtt",
    "m_bbtt_scaled",
    "m_bb_scaled",
    "m_tt_scaled",
    "log_pt_bb",
    "log_pt_tt",
    "log_pt_bbtt",
    "dr_bb",
    "dr_tt",
    "dphi_bb_tt",
    "log_ht",
    "n_jets_scaled",
    "log_pt_b1",
    "log_pt_b2",
    "log_pt_tau1",
    "log_pt_tau2",
)

# ``p3`` input mode: per jet only the tag bits and the 3-momentum; per event only the invariant masses.
JET_FEATURE_NAMES_P3 = ("btagged", "ctagged", "tautagged", "px", "py", "pz")
EVENT_FEATURE_NAMES_P3 = ("m_bbtt", "m_bb", "m_tt")
FEATURE_MODES = ("legacy", "p3")


def jet_feature_names(mode: str = "legacy") -> tuple[str, ...]:
    """Per-jet feature names of input ``mode`` (``legacy`` or ``p3``)."""
    return {"legacy": JET_FEATURE_NAMES, "p3": JET_FEATURE_NAMES_P3}[mode]


def event_feature_names(mode: str = "legacy") -> tuple[str, ...]:
    """Per-event feature names of input ``mode`` (``legacy`` or ``p3``)."""
    return {"legacy": EVENT_FEATURE_NAMES, "p3": EVENT_FEATURE_NAMES_P3}[mode]




def masses_from_invariants(evt_invariants: np.ndarray) -> np.ndarray:
    """(n, 3) float64 (m_bbtt, m_bb, m_tt) in GeV from the 16 event invariants."""
    inv = np.asarray(evt_invariants, dtype=np.float64)
    return inv[:, 1:4] * np.array([300.0, 125.0, 100.0])


def _massless_invariant_mass(p3: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Compute invariant mass assuming massless jets, matching Rivet/old analysis."""
    masked = p3 * mask[..., None]
    energy = np.linalg.norm(masked, axis=-1)
    etot = energy.sum(axis=-1)
    ptot = masked.sum(axis=-2)
    m2 = np.maximum(etot * etot - np.sum(ptot * ptot, axis=-1), 0.0)
    return np.sqrt(m2)


def _compute_jet_kinematic_features(raw_jets: np.ndarray, jet_mask: np.ndarray) -> np.ndarray:
    """Convert raw (btag, ctag, tautag, px, py, pz) into 11 per-jet features."""
    tags = raw_jets[..., 0:3].astype(np.float32)
    px = raw_jets[..., 3].astype(np.float64)
    py = raw_jets[..., 4].astype(np.float64)
    pz = raw_jets[..., 5].astype(np.float64)

    pt = np.sqrt(px * px + py * py)
    p_mag = np.sqrt(pt * pt + pz * pz)
    pt_safe = np.maximum(pt, 1e-3)
    p_safe = np.maximum(p_mag, 1e-3)

    eta = np.arcsinh(pz / pt_safe)
    cos_phi = px / pt_safe
    sin_phi = py / pt_safe
    log_pt = np.log(pt_safe / 50.0)
    log_p = np.log(p_safe / 50.0)

    cont = np.stack(
        [
            log_pt,
            eta,
            cos_phi,
            sin_phi,
            log_p,
            px / 100.0,
            py / 100.0,
            pz / 100.0,
        ],
        axis=-1,
    ).astype(np.float32)
    feats = np.concatenate([tags, cont], axis=-1)
    feats = feats * jet_mask[..., None].astype(np.float32)
    return feats



def compute_event_invariants(
    p3: np.ndarray,
    is_b: np.ndarray,
    is_tau: np.ndarray,
    jet_counts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact 2b+2tau invariant features from unclipped jets.

    Returns (invariants, m_bbtt, m_bb, m_tt).
    """
    n_evt = p3.shape[0]
    btau = is_b | is_tau
    m_bbtt = _massless_invariant_mass(p3, btau)
    m_bb = _massless_invariant_mass(p3, is_b)
    m_tt = _massless_invariant_mass(p3, is_tau)

    # Extract exact 2 b-jets and 2 tau-jets per event (row-major nonzero order; pT sorting is done below)
    b_rows, b_cols = np.nonzero(is_b)
    t_rows, t_cols = np.nonzero(is_tau)
    b_p3 = p3[b_rows, b_cols].reshape(n_evt, 2, 3)
    t_p3 = p3[t_rows, t_cols].reshape(n_evt, 2, 3)

    # Sort each pair by pT descending for deterministic leading/subleading assignment
    b_pt = np.hypot(b_p3[:, :, 0], b_p3[:, :, 1])
    b_order = np.argsort(-b_pt, axis=1)
    b_p3 = np.take_along_axis(b_p3, b_order[:, :, None], axis=1)
    b_pt = np.take_along_axis(b_pt, b_order, axis=1)

    t_pt = np.hypot(t_p3[:, :, 0], t_p3[:, :, 1])
    t_order = np.argsort(-t_pt, axis=1)
    t_p3 = np.take_along_axis(t_p3, t_order[:, :, None], axis=1)
    t_pt = np.take_along_axis(t_pt, t_order, axis=1)

    def _eta_phi(vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pt = np.maximum(np.hypot(vec[..., 0], vec[..., 1]), 1e-3)
        eta = np.arcsinh(vec[..., 2] / pt)
        phi = np.arctan2(vec[..., 1], vec[..., 0])
        return eta, phi

    def _delta_r(v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
        e1, p1 = _eta_phi(v1)
        e2, p2 = _eta_phi(v2)
        dphi = np.arctan2(np.sin(p1 - p2), np.cos(p1 - p2))
        return np.hypot(e1 - e2, dphi)

    p_bb = b_p3.sum(axis=1)
    p_tt = t_p3.sum(axis=1)
    p_bbtt = p_bb + p_tt

    pt_bb = np.hypot(p_bb[:, 0], p_bb[:, 1])
    pt_tt = np.hypot(p_tt[:, 0], p_tt[:, 1])
    pt_bbtt = np.hypot(p_bbtt[:, 0], p_bbtt[:, 1])

    dr_bb = _delta_r(b_p3[:, 0], b_p3[:, 1])
    dr_tt = _delta_r(t_p3[:, 0], t_p3[:, 1])

    phi_bb = np.arctan2(p_bb[:, 1], p_bb[:, 0])
    phi_tt = np.arctan2(p_tt[:, 1], p_tt[:, 0])
    dphi_bb_tt = np.abs(np.arctan2(np.sin(phi_bb - phi_tt), np.cos(phi_bb - phi_tt)))

    all_pt = np.hypot(p3[:, :, 0], p3[:, :, 1])
    ht = np.sum(all_pt, axis=1)

    invariants = np.stack(
        [
            np.log(np.maximum(m_bbtt, 1.0) / 300.0),
            m_bbtt / 300.0,
            m_bb / 125.0,
            m_tt / 100.0,
            np.log((pt_bb + 1.0) / 100.0),
            np.log((pt_tt + 1.0) / 100.0),
            np.log((pt_bbtt + 1.0) / 50.0),
            dr_bb,
            dr_tt,
            dphi_bb_tt,
            np.log(np.maximum(ht, 1.0) / 200.0),
            jet_counts.astype(np.float64) / 5.0,
            np.log(np.maximum(b_pt[:, 0], 1.0) / 50.0),
            np.log(np.maximum(b_pt[:, 1], 1.0) / 50.0),
            np.log(np.maximum(t_pt[:, 0], 1.0) / 50.0),
            np.log(np.maximum(t_pt[:, 1], 1.0) / 50.0),
        ],
        axis=-1,
    ).astype(np.float32)

    return invariants, m_bbtt, m_bb, m_tt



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


def raw_jet_features(raw_jets: np.ndarray, jet_mask: np.ndarray, mode: str = "legacy") -> np.ndarray:
    """Unstandardised per-jet features of input ``mode`` (masked jets zeroed)."""
    if mode == "legacy":
        return _compute_jet_kinematic_features(raw_jets, jet_mask)
    if mode == "p3":
        return (raw_jets[..., 0:6].astype(np.float32) * jet_mask[..., None].astype(np.float32)).astype(np.float32)
    raise ValueError(f"unknown input feature mode {mode!r}")


def raw_event_features(evt_invariants: np.ndarray, mode: str = "legacy") -> np.ndarray:
    """Unstandardised per-event features of input ``mode`` from the 16 event invariants."""
    if mode == "legacy":
        return np.asarray(evt_invariants, dtype=np.float32)
    if mode == "p3":
        return masses_from_invariants(evt_invariants).astype(np.float32)
    raise ValueError(f"unknown input feature mode {mode!r}")


def select_2b2tau(raw_jets: np.ndarray, jet_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(is_b, is_tau, pass): b-tagged jets, tau-tagged non-b jets, and exactly-2b+2tau events."""
    is_b = jet_mask & (raw_jets[..., 0] == 1.0)
    is_tau = jet_mask & (raw_jets[..., 2] == 1.0) & (~is_b)
    return is_b, is_tau, (is_b.sum(axis=1) == 2) & (is_tau.sum(axis=1) == 2)


@dataclass(frozen=True)
class ShapePrior:
    """Prior of the JES / TES / JER shape nuisances (as ``physics.CombinedNormAndShapeNuisanceModel``):
    jes = exp(jes_sigma z1), tes = exp(tes_sigma z2), jer width = jer_sigma |z3|, z ~ N(0, 1)."""

    jes_sigma: float = 0.03
    tes_sigma: float = 0.03
    jer_sigma: float = 0.05

    def sample(self, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(jes, tes, jer) per event, each (n,) float64."""
        z = rng.normal(size=(3, n))
        return np.exp(self.jes_sigma * z[0]), np.exp(self.tes_sigma * z[1]), self.jer_sigma * np.abs(z[2])

    def to_dict(self) -> dict[str, float]:
        return {"jes_sigma": self.jes_sigma, "tes_sigma": self.tes_sigma, "jer_sigma": self.jer_sigma}


@dataclass(frozen=True)
class DetectorResponse:
    """Fixed Gaussian momentum response of the visible jets (see module docstring).

    sigma/pT = sqrt((N/pT)^2 + S^2/pT + C^2), pT in GeV; ``jet_*`` for all non-tau jets (b-tagged
    and others), ``tau_*`` for tau-tagged non-b jets (visible hadronic tau). Defaults are roughly
    ATLAS-like: jets 14% at 50 GeV, 10% at 100 GeV; tau jets 12% at 30 GeV, 7% at 100 GeV.
    """

    jet_noise: float = 3.0  # GeV
    jet_stochastic: float = 0.8  # sqrt(GeV)
    jet_constant: float = 0.05
    tau_noise: float = 0.0
    tau_stochastic: float = 0.6
    tau_constant: float = 0.04
    seed: int = 20261130

    def resolution(self, pt: np.ndarray, is_tau: np.ndarray) -> np.ndarray:
        """Relative pT resolution sigma/pT per jet."""
        pt = np.maximum(np.asarray(pt, dtype=np.float64), 1.0)
        n = np.where(is_tau, self.tau_noise, self.jet_noise)
        st = np.where(is_tau, self.tau_stochastic, self.jet_stochastic)
        c = np.where(is_tau, self.tau_constant, self.jet_constant)
        return np.sqrt((n / pt) ** 2 + st**2 / pt + c**2)

    def smear_jets(self, raw_jets: np.ndarray, jet_mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Smeared copy of (n, J, 6) raw jets: 3-momentum times max(0.01, 1 + sigma z); padding stays 0."""
        is_b = jet_mask & (raw_jets[..., 0] == 1.0)
        is_tau = jet_mask & (raw_jets[..., 2] == 1.0) & (~is_b)
        pt = np.hypot(raw_jets[..., 3].astype(np.float64), raw_jets[..., 4].astype(np.float64))
        z = rng.normal(size=pt.shape)
        f = np.maximum(0.01, 1.0 + self.resolution(pt, is_tau) * z) * jet_mask
        out = raw_jets.copy()
        out[..., 3:6] = (raw_jets[..., 3:6].astype(np.float64) * f[..., None]).astype(raw_jets.dtype)
        return out

    def apply(self, batch: "EventBatch", rng: np.random.Generator) -> tuple["EventBatch", np.ndarray]:
        """Reconstructed-level events (invariants recomputed) and their 2b+2tau re-selection flag."""
        return batch.with_jets(self.smear_jets(batch.raw_jets, batch.jet_mask, rng))

    def rng_for(self, process: str) -> np.random.Generator:
        """Deterministic generator for one process's events (fixed response realisation)."""
        return np.random.default_rng([self.seed, zlib.crc32(process.encode())])

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "DetectorResponse | None":
        return None if d is None else cls(**d)


@dataclass
class EventBatch:
    """Raw description of n selected events (see module docstring)."""

    raw_jets: np.ndarray  # (n, max_jets, 6) float32: btag, ctag, tautag, px, py, pz (GeV)
    jet_mask: np.ndarray  # (n, max_jets) bool
    invariants: np.ndarray  # (n, 16) float32, ``EVENT_FEATURE_NAMES``

    def __len__(self) -> int:
        return int(self.raw_jets.shape[0])

    @property
    def masses(self) -> np.ndarray:
        """(n, 3) float64 (m_bbtt, m_bb, m_tt) in GeV."""
        return masses_from_invariants(self.invariants)

    def take(self, idx: np.ndarray | slice) -> "EventBatch":
        return EventBatch(self.raw_jets[idx], self.jet_mask[idx], self.invariants[idx])

    @staticmethod
    def concat(batches: list["EventBatch"]) -> "EventBatch":
        return EventBatch(
            np.concatenate([b.raw_jets for b in batches]),
            np.concatenate([b.jet_mask for b in batches]),
            np.concatenate([b.invariants for b in batches]),
        )

    @classmethod
    def from_jets(cls, raw_jets: np.ndarray, jet_mask: np.ndarray, n_jets: np.ndarray | None = None) -> tuple["EventBatch", np.ndarray]:
        """Recompute invariants from (truncated) jets; returns (batch, pass_2b2tau).

        ``n_jets`` (full jet multiplicity) defaults to the number of stored jets. Events failing the
        selection get all-zero invariants.
        """
        is_b, is_tau, ok = select_2b2tau(raw_jets, jet_mask)
        inv = np.zeros((raw_jets.shape[0], len(EVENT_FEATURE_NAMES)), dtype=np.float32)
        counts = jet_mask.sum(axis=1) if n_jets is None else np.asarray(n_jets)
        if np.any(ok):
            inv[ok] = compute_event_invariants(
                raw_jets[ok, :, 3:6].astype(np.float64), is_b[ok], is_tau[ok], counts[ok]
            )[0]
        return cls(raw_jets, jet_mask, inv), ok

    def shifted(
        self,
        jes_scale: np.ndarray | float = 1.0,
        tes_scale: np.ndarray | float = 1.0,
        jer_sigma: np.ndarray | float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> tuple["EventBatch", np.ndarray]:
        """JES/TES/JER-shifted events (per-event or scalar factors) and their re-selection flag."""
        raw = apply_shape_nuisance_to_raw_jets(self.raw_jets, self.jet_mask, jes_scale, tes_scale, jer_sigma, rng=rng)
        return self.with_jets(raw)

    def with_jets(self, raw_jets: np.ndarray) -> tuple["EventBatch", np.ndarray]:
        """These events with modified jet momenta (same mask and n_jets); invariants recomputed."""
        n_jets = np.rint(self.invariants[:, EVENT_FEATURE_NAMES.index("n_jets_scaled")] * 5.0).astype(np.int64)
        return EventBatch.from_jets(raw_jets, self.jet_mask, n_jets)


@dataclass
class EventFeaturizer:
    """Input mode + standardisation fitted on training events; maps ``EventBatch`` -> network inputs."""

    jet_mean: np.ndarray  # (F_jet,) float32 (tag columns 0)
    jet_std: np.ndarray  # (F_jet,) float32 (tag columns 1)
    evt_mean: np.ndarray  # (F_evt,) float32
    evt_std: np.ndarray  # (F_evt,) float32
    mode: str = "legacy"
    response: DetectorResponse | None = None  # detector response the events were smeared with

    # ---- construction / persistence -------------------------------------------------------------
    @classmethod
    def fit(cls, events: EventBatch, mode: str = "p3", response: DetectorResponse | None = None) -> "EventFeaturizer":
        """Fit the standardisation on ``events`` (unmasked jets, all events), already smeared with
        ``response`` if one is given (it is recorded, not applied)."""
        jf = raw_jet_features(events.raw_jets, events.jet_mask, mode)
        fz = fit_feature_stats(jf[events.jet_mask], raw_event_features(events.invariants, mode), mode)
        fz.response = response
        return fz

    def to_dict(self) -> dict[str, Any]:
        """Plain dict of the four arrays and the mode (for checkpointing)."""
        return {"jet_mean": self.jet_mean, "jet_std": self.jet_std, "evt_mean": self.evt_mean,
                "evt_std": self.evt_std, "mode": self.mode,
                "response": None if self.response is None else self.response.to_dict()}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "EventFeaturizer":
        """Inverse of ``to_dict`` (checkpoints written before input modes existed load as ``legacy``)."""
        return cls(
            jet_mean=np.asarray(d["jet_mean"], dtype=np.float32),
            jet_std=np.asarray(d["jet_std"], dtype=np.float32),
            evt_mean=np.asarray(d["evt_mean"], dtype=np.float32),
            evt_std=np.asarray(d["evt_std"], dtype=np.float32),
            mode=str(d.get("mode", "legacy")),
            response=DetectorResponse.from_dict(d.get("response")),
        )

    def same_as(self, other: "EventFeaturizer | None") -> bool:
        """True if ``other`` produces identical features (same mode and standardisation)."""
        if other is None:
            return False
        if other is self:
            return True
        return self.mode == other.mode and self.response == other.response and all(
            np.array_equal(getattr(self, k), getattr(other, k)) for k in ("jet_mean", "jet_std", "evt_mean", "evt_std")
        )

    @property
    def jet_dim(self) -> int:
        return int(len(self.jet_mean))

    @property
    def evt_dim(self) -> int:
        return int(len(self.evt_mean))

    # ---- features -----------------------------------------------------------------------------------
    def jets(self, raw_jets: np.ndarray, jet_mask: np.ndarray) -> np.ndarray:
        """(n, J, F_jet) float32 standardised per-jet features; padding exactly 0."""
        jf = (raw_jet_features(raw_jets, jet_mask, self.mode) - self.jet_mean) / self.jet_std
        return (jf * jet_mask[..., None]).astype(np.float32)

    def events(self, invariants: np.ndarray) -> np.ndarray:
        """(n, F_evt) float32 standardised per-event features."""
        return ((raw_event_features(invariants, self.mode) - self.evt_mean) / self.evt_std).astype(np.float32)

    def __call__(self, batch: EventBatch, augment_rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(jet_feats, jet_mask, evt_feats) for ``batch``; augmented if ``augment_rng`` is given."""
        jf = self.jets(batch.raw_jets, batch.jet_mask)
        if augment_rng is not None:
            jf = self.augment(jf, batch.jet_mask, augment_rng)
        return jf, batch.jet_mask, self.events(batch.invariants)

    def pool_inputs(
        self, pool: "SplitProcessPool", idx: np.ndarray | slice | None = None, augment_rng: np.random.Generator | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Inputs for events ``idx`` (default all) of ``pool``: the cached pool features when the pool was
        built with an identical featurizer, otherwise rebuilt from the pool's raw events."""
        sel = slice(None) if idx is None else idx
        if self.same_as(pool.featurizer):
            jf, jm, ef = pool.jet_features[sel], pool.jet_mask[sel], pool.evt_features[sel]
            if augment_rng is not None:
                jf = self.augment(jf, jm, augment_rng)
            return jf, jm, ef
        if pool.invariants is None:
            raise ValueError(f"pool {pool.name!r} has no raw invariants and was built with another featurizer")
        if pool.featurizer is not None and pool.featurizer.response != self.response:
            raise ValueError(
                f"pool {pool.name!r} events were built with detector response {pool.featurizer.response}, this "
                f"featurizer expects {self.response}; rebuild the splits with the matching DataConfig.detector_smearing"
            )
        return self(pool.events(sel), augment_rng)

    # ---- exact symmetry augmentation ----------------------------------------------------------------
    def augment(self, jet_feats: np.ndarray, jet_mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """One random global azimuthal rotation and one random eta -> -eta flip per event.

        The generated samples are invariant under both, so every class density is unchanged; the
        event features (masses, and all legacy invariants) are invariant. Acts on standardised jet
        features (n, J, F_jet); padding stays 0.
        """
        ix = {n: i for i, n in enumerate(jet_feature_names(self.mode))}
        if self.mode == "p3":
            rot, flip = [(ix["px"], ix["py"])], [ix["pz"]]
        else:
            rot, flip = [(ix["cos_phi"], ix["sin_phi"]), (ix["px_scaled"], ix["py_scaled"])], [ix["eta"], ix["pz_scaled"]]
        n = jet_feats.shape[0]
        x = jet_feats.astype(np.float64) * self.jet_std + self.jet_mean
        phi = rng.uniform(0.0, 2.0 * np.pi, size=(n, 1))
        c, s = np.cos(phi), np.sin(phi)
        sgn = np.where(rng.uniform(size=(n, 1)) < 0.5, -1.0, 1.0)
        out = x.copy()
        for a, b in rot:
            out[..., a] = c * x[..., a] - s * x[..., b]
            out[..., b] = s * x[..., a] + c * x[..., b]
        for a in flip:
            out[..., a] = sgn * x[..., a]
        return (((out - self.jet_mean) / self.jet_std) * jet_mask[..., None]).astype(np.float32)


FeatureStats = EventFeaturizer  # historical name, used in checkpoints and signatures


def fit_feature_stats(jet_vecs: np.ndarray, evt_vecs: np.ndarray, mode: str = "legacy") -> EventFeaturizer:
    """Standardisation from unmasked training jets (n_jets, F_jet) and events (n_evt, F_evt).

    ``legacy``: per-column mean/std. ``p3``: symmetry-preserving whitening of the 3-momenta. By the
    azimuthal and eta -> -eta symmetry the mean is 0 and px, py, pz are uncorrelated with
    var(px) = var(py), so px and py share one RMS scale, pz has its own and no shift is applied;
    a global rotation / flip then acts linearly on the standardised features. Masses: mean/std.
    Tag columns are left as 0/1 in both modes.
    """
    if mode == "legacy":
        jm = jet_vecs.mean(axis=0)
        js = np.maximum(jet_vecs.std(axis=0), 1e-5)
    elif mode == "p3":
        jm = np.zeros(jet_vecs.shape[1])
        p = jet_vecs[:, 3:6].astype(np.float64)
        s_t = max(float(np.sqrt(0.5 * np.mean(p[:, 0] ** 2 + p[:, 1] ** 2))), 1e-5)
        s_z = max(float(np.sqrt(np.mean(p[:, 2] ** 2))), 1e-5)
        js = np.array([1.0, 1.0, 1.0, s_t, s_t, s_z])
    else:
        raise ValueError(f"unknown input feature mode {mode!r}")
    jm, js = jm.astype(np.float32), js.astype(np.float32)
    jm[:3], js[:3] = 0.0, 1.0
    em = evt_vecs.mean(axis=0).astype(np.float32)
    es = np.maximum(evt_vecs.std(axis=0), 1e-5).astype(np.float32)
    return EventFeaturizer(jet_mean=jm, jet_std=js, evt_mean=em, evt_std=es, mode=mode)


def featurize_raw_jets(
    raw_jets: np.ndarray, jet_mask: np.ndarray, stats: EventFeaturizer, n_jets: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(jet_features, evt_features, pass_2b2tau) from (possibly shifted) jets; see ``EventBatch.from_jets``."""
    batch, ok = EventBatch.from_jets(raw_jets, jet_mask, n_jets)
    jf, _, ef = stats(batch)
    return jf, ef, ok
