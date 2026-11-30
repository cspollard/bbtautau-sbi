"""Event data: Rivet CSV parsing, selection, .npz caching, feature engineering and splitting.

Inputs: one CSV per process (``HH``, ``top``, ``DYbb``, ``ZH``, ``higgs``) written by
``rivet/tautaujets.cc`` -- one row per jet: ``eventnumber, btagged, ctagged, tautagged, px, py, pz``
plus weight columns, selected by header name -- and an optional ``<name>.csv.meta`` with
``n_gen=<events generated>`` (otherwise ``max(eventnumber) + 1`` is used).

Selection (``parse_and_select_process``): exactly 2 b-tagged jets and exactly 2 tau-tagged
(non-b) jets, applied on the full jet list; no mass-window cut is applied here. Jets are then
pT-sorted and padded/truncated to ``max_jets``. Weights are cross sections in pb scaled by
``lumi / n_gen`` (shape (N, 1) for backgrounds, (N, 3) for HH in the
(kl=1, kl=0, kl=2) basis; any three kappa_lambda weight columns are mapped onto it by exact
quadratic interpolation, see ``_read_weight_columns``).

Caching: ``load_or_build_process_cache`` stores the selected arrays in
``<cache_dir>/bbtautau_2b2tau_maxjets<J>_lumi<L>.npz``. The cache is NOT invalidated when a CSV or
``.meta`` changes -- delete it after regenerating inputs.

Features: all network inputs are built by ``features.EventFeaturizer`` (``FeatureStats`` is an
alias) from the raw event description ``features.EventBatch`` (truncated jets + the 16 event
invariants computed here from the full jet list); see ``features.py`` for the two input modes
(``p3`` default, ``legacy``). ``build_splits`` fits the featurizer on train_s1 + train_s3 only and
caches each pool's features; ``SplitProcessPool.events()`` returns the raw events so any consumer
can rebuild, shift or augment them with any featurizer.

Splitting (``build_splits``): each process is split into disjoint ``train_s1 / train_s3 / val / test``
pools (default 35/25/20/20, ``DataConfig.split_seed``) and weights are multiplied by
``n_total / n_split`` so that every pool preserves the process yield.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .config import DataConfig
from .features import (  # noqa: F401  (re-exported for compatibility)
    EVENT_FEATURE_NAMES,
    EVENT_FEATURE_NAMES_P3,
    FEATURE_MODES,
    JET_FEATURE_NAMES,
    JET_FEATURE_NAMES_P3,
    DetectorResponse,
    EventBatch,
    EventFeaturizer,
    FeatureStats,
    compute_event_invariants,
    event_feature_names,
    featurize_raw_jets,
    fit_feature_stats,
    jet_feature_names,
    masses_from_invariants,
    raw_event_features,
    raw_jet_features,
)

_compute_event_invariants_from_full_jets = compute_event_invariants


@dataclass
class ProcessData:
    """Selected MC events for a single physics process before split/standardization.

    ``weights`` already include ``lumi / n_gen``; ``n_csv_events`` counts events present in the CSV
    (events failing the Rivet preselection are absent but counted in ``n_gen``).
    """

    name: str
    raw_jets: np.ndarray  # (N_evt, max_jets, 6) float32: btag, ctag, tautag, px, py, pz
    jet_mask: np.ndarray  # (N_evt, max_jets) bool
    evt_invariants: np.ndarray  # (N_evt, F_evt) float32
    weights: np.ndarray  # (N_evt, 1 or 3) float64 scaled to LUMI / N_gen
    n_gen: int
    n_csv_events: int

    @property
    def num_events(self) -> int:
        """Number of selected events."""
        return int(self.raw_jets.shape[0])



@dataclass
class SplitProcessPool:
    """One split (train/val/test) for a single physics process.

    ``raw_jets``, ``jet_mask`` and ``invariants`` are the raw events (``events()``); ``jet_features`` and
    ``evt_features`` cache ``featurizer(events())``. Use ``EventFeaturizer.pool_inputs`` to get
    inputs for a possibly different featurizer.
    """

    name: str
    jet_features: np.ndarray  # (N_split, max_jets, F_jet) float32 (standardized)
    jet_mask: np.ndarray      # (N_split, max_jets) bool
    evt_features: np.ndarray  # (N_split, F_evt) float32 (standardized)
    raw_jets: np.ndarray      # (N_split, max_jets, 6) float32: btag, ctag, tautag, px, py, pz
    weights: np.ndarray       # (N_split, 1 or 3) float64, compensated for split fraction
    invariants: np.ndarray | None = None  # (N_split, 16) float32 event invariants (full jet list)
    featurizer: EventFeaturizer | None = None  # featurizer that produced the cached features

    @property
    def num_events(self) -> int:
        """Number of events in this pool."""
        return int(self.jet_features.shape[0])

    @property
    def masses(self) -> np.ndarray | None:
        """(N_split, 3) float64 (m_bbtt, m_bb, m_tt) in GeV, or None without invariants."""
        return None if self.invariants is None else masses_from_invariants(self.invariants)

    def events(self, idx: np.ndarray | slice | None = None) -> EventBatch:
        """Raw events ``idx`` (default all) as an ``EventBatch``."""
        if self.invariants is None:
            raise ValueError(f"pool {self.name!r} has no event invariants")
        sel = slice(None) if idx is None else idx
        return EventBatch(self.raw_jets[sel], self.jet_mask[sel], self.invariants[sel])



@dataclass
class SplitDataset:
    """All processes in a single split (``train_s1``, ``train_s3``, ``val`` or ``test``)."""

    split_name: str
    processes: dict[str, SplitProcessPool]
    backgrounds: tuple[str, ...]
    signal: str

    def process_names(self) -> list[str]:
        """Background names followed by the signal name."""
        return list(self.backgrounds) + [self.signal]



_JET_COLUMNS = ("eventnumber", "btagged", "ctagged", "tautagged", "px", "py", "pz")
_KL_BASIS = (1.0, 0.0, 2.0)  # column order of HH weights used everywhere downstream (nom, kl0, kl2)


def _parse_kl_column(name: str) -> float | None:
    """kappa_lambda of a weight column: weight_kl<x> -> x ('p' = '.', 'm' = '-'); legacy weight_nom -> None."""
    if not name.startswith("weight_kl"):
        return None
    tag = name[len("weight_kl"):].replace("p", ".").replace("m", "-")
    try:
        return float(tag)
    except ValueError as exc:
        raise ValueError(f"Cannot parse kappa_lambda from weight column {name!r}") from exc


def _read_weight_columns(rows: np.ndarray, header: list[str], csv_path: Path) -> np.ndarray:
    """Return per-event weights selected by header name.

    * Only ``weight_nom``: unweighted background sample -> shape (N, 1).
    * ``weight_kl<x>`` columns (written by rivet/tautaujets.cc from the HepMC weight
      names): HH sample with kappa_lambda reweighting. Any three distinct kappa_lambda
      points determine the quadratic w(kl) exactly, so the weights are mapped onto the
      (kl=1, kl=0, kl=2) basis used downstream via Lagrange interpolation -> shape (N, 3).
      Extra points are used as a consistency check.
    * Legacy HH files (``weight_nom, weight_kl0, weight_kl2``) are read with
      ``weight_nom`` taken as kl=1; this is only correct for samples generated at kl=1.
    """
    wcols = [(i, h) for i, h in enumerate(header) if h.startswith("weight_")]
    if [h for _, h in wcols] == ["weight_nom"]:
        return rows[:, [wcols[0][0]]]

    points: dict[float, int] = {}
    legacy_nom = None
    for i, h in wcols:
        kl = _parse_kl_column(h)
        if kl is None:
            if h == "weight_nom":
                legacy_nom = i
                continue
            raise ValueError(f"{csv_path}: unrecognised weight column {h!r}")
        points.setdefault(kl, i)  # duplicate kl points: keep the first (nominal comes first)
    if legacy_nom is not None:
        if 1.0 in points:
            raise ValueError(f"{csv_path}: both weight_nom and weight_kl1 present; ambiguous nominal")
        print(f"[data] {csv_path.name}: legacy header, treating weight_nom as kappa_lambda=1")
        points = {1.0: legacy_nom, **points}

    if len(points) < 3:
        raise ValueError(
            f"{csv_path}: need >= 3 distinct kappa_lambda weight columns for HH reweighting, found {sorted(points)}"
        )

    if all(k in points for k in _KL_BASIS):
        use = list(_KL_BASIS)
    else:
        use = list(points)[:3]
        print(f"[data] {csv_path.name}: building (kl=1, 0, 2) weights from kappa_lambda points {use}")
    w_use = rows[:, [points[k] for k in use]]

    def lagrange(targets: tuple[float, ...] | list[float]) -> np.ndarray:
        # (len(targets), 3) matrix L with w(target) = sum_j w(use_j) * L[target, j]
        mat = np.ones((len(targets), 3))
        for t_idx, t in enumerate(targets):
            for j in range(3):
                for m in range(3):
                    if m != j:
                        mat[t_idx, j] *= (t - use[m]) / (use[j] - use[m])
        return mat

    weights = w_use @ lagrange(_KL_BASIS).T

    extra = [k for k in points if k not in use]
    if extra:
        pred = w_use @ lagrange(extra).T
        actual = rows[:, [points[k] for k in extra]]
        rel = np.abs(pred.sum(axis=0) - actual.sum(axis=0)) / np.maximum(np.abs(actual.sum(axis=0)), 1e-300)
        print(
            f"[data] {csv_path.name}: quadratic-in-kappa_lambda check on extra points {extra}: "
            f"relative yield mismatch {np.array2string(rel, precision=2)}"
        )
    return weights


def parse_and_select_process(
    csv_path: Path,
    name: str,
    max_jets: int = 12,
    lumi_pb_inv: float = 100_000.0,
) -> ProcessData:
    """Load a Rivet CSV, apply the exactly-2b+2tau tag-count selection (no mass cuts) and normalise weights.

    Args:
        csv_path: ``<name>.csv``; ``<name>.csv.meta`` (``n_gen=``) is read if present.
        name: process name stored in the result.
        max_jets: jets kept per event after pT sorting (padded with masked zeros).
        lumi_pb_inv: luminosity in pb^-1; weights become ``lumi / n_gen * weight``.

    Columns are selected by header name, never by position (see ``_read_weight_columns``).
    Raises ``ValueError`` on missing columns, non-increasing event numbers or a missing ``n_gen``.
    """
    with open(csv_path) as fh:
        header = [h.strip() for h in fh.readline().split(",")]
    data = np.loadtxt(csv_path, delimiter=",", skiprows=1, dtype=np.float64)
    if data.ndim == 1:
        data = data[None, :]
    if data.shape[1] != len(header):
        raise ValueError(f"{csv_path}: header has {len(header)} columns but rows have {data.shape[1]}")

    col = {h: i for i, h in enumerate(header)}
    missing = [c for c in _JET_COLUMNS if c not in col]
    if missing:
        raise ValueError(f"{csv_path}: missing required columns {missing} (header: {header})")

    evnum = data[:, col["eventnumber"]].astype(np.int64)
    change = np.nonzero(np.diff(evnum) != 0)[0] + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [len(evnum)]))
    if not np.all(np.diff(evnum[starts]) > 0):
        raise ValueError(f"Event numbers in {csv_path} are not strictly increasing per event block")

    n_csv_events = int(len(starts))
    meta_path = Path(f"{csv_path}.meta")
    if meta_path.exists():
        n_gen = None
        for line in meta_path.read_text().splitlines():
            if line.startswith("n_gen="):
                n_gen = int(line.split("=", 1)[1].strip())
                break
        if n_gen is None:
            raise ValueError(f"Missing n_gen= in {meta_path}")
    else:
        n_gen = int(evnum.max()) + 1
    counts = ends - starts
    max_full = int(counts.max())

    jets_feat = data[:, [col[c] for c in _JET_COLUMNS[1:]]]
    weights_raw = _read_weight_columns(data[starts], header, csv_path)  # (n_csv_events, 1 or 3)

    full_jets = np.zeros((n_csv_events, max_full, 6), dtype=np.float64)
    full_mask = np.zeros((n_csv_events, max_full), dtype=bool)
    for j in range(max_full):
        valid = counts > j
        full_jets[valid, j] = jets_feat[starts[valid] + j]
        full_mask[valid, j] = True

    is_b = full_mask & (full_jets[:, :, 0] == 1)
    is_tau = full_mask & (full_jets[:, :, 2] == 1) & (~is_b)
    sel_tags = (is_b.sum(axis=1) == 2) & (is_tau.sum(axis=1) == 2)

    full_jets_tag = full_jets[sel_tags]
    is_b_tag = is_b[sel_tags]
    is_tau_tag = is_tau[sel_tags]
    counts_tag = counts[sel_tags]

    invariants_tag, m_bbtt, m_bb, m_tt = _compute_event_invariants_from_full_jets(
        full_jets_tag[:, :, 3:6],
        is_b_tag,
        is_tau_tag,
        counts_tag,
    )

    sel_idx = np.nonzero(sel_tags)[0]
    invariants = invariants_tag
    weights = (lumi_pb_inv / float(n_gen)) * weights_raw[sel_idx]

    # Sort jets per selected event by pT descending and clip/pad to max_jets
    n_sel = len(sel_idx)
    sel_full_jets = full_jets[sel_idx]
    sel_full_mask = full_mask[sel_idx]
    pt_all = np.where(
        sel_full_mask,
        np.hypot(sel_full_jets[:, :, 3], sel_full_jets[:, :, 4]),
        -1.0,
    )
    order = np.argsort(-pt_all, axis=1)[:, :max_jets]
    row_idx = np.arange(n_sel)[:, None]
    clipped_jets = sel_full_jets[row_idx, order].astype(np.float32)
    clipped_mask = sel_full_mask[row_idx, order]

    if max_full < max_jets:
        pad_n = max_jets - max_full
        clipped_jets = np.pad(clipped_jets, ((0, 0), (0, pad_n), (0, 0)))
        clipped_mask = np.pad(clipped_mask, ((0, 0), (0, pad_n)))

    return ProcessData(
        name=name,
        raw_jets=clipped_jets,
        jet_mask=clipped_mask,
        evt_invariants=invariants,
        weights=weights.astype(np.float64),
        n_gen=n_gen,
        n_csv_events=n_csv_events,
    )


def load_or_build_process_cache(cfg: DataConfig) -> dict[str, ProcessData]:
    """Return ``{process: ProcessData}`` for ``cfg.backgrounds + [cfg.signal]``.

    Reads ``cfg.cache_dir/bbtautau_2b2tau_maxjets<J>_lumi<L>.npz`` if it exists (without checking
    that the CSVs are unchanged); otherwise parses ``cfg.data_dir/<name>.csv`` and writes the cache.
    """
    cfg.cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cfg.cache_dir / f"bbtautau_2b2tau_maxjets{cfg.max_jets}_lumi{int(round(cfg.lumi_pb_inv))}.npz"
    proc_names = list(cfg.backgrounds) + [cfg.signal]

    if cache_path.exists():
        loaded = np.load(cache_path, allow_pickle=False)
        processes: dict[str, ProcessData] = {}
        for name in proc_names:
            processes[name] = ProcessData(
                name=name,
                raw_jets=loaded[f"{name}_raw_jets"],
                jet_mask=loaded[f"{name}_jet_mask"],
                evt_invariants=loaded[f"{name}_evt_invariants"],
                weights=loaded[f"{name}_weights"],
                n_gen=int(loaded[f"{name}_n_gen"][0]),
                n_csv_events=int(loaded[f"{name}_n_csv_events"][0]),
            )
        return processes

    processes = {}
    payload: dict[str, np.ndarray] = {}
    for name in proc_names:
        csv_path = cfg.data_dir / f"{name}.csv"
        proc = parse_and_select_process(
            csv_path=csv_path,
            name=name,
            max_jets=cfg.max_jets,
            lumi_pb_inv=cfg.lumi_pb_inv,
        )
        processes[name] = proc
        payload[f"{name}_raw_jets"] = proc.raw_jets
        payload[f"{name}_jet_mask"] = proc.jet_mask
        payload[f"{name}_evt_invariants"] = proc.evt_invariants
        payload[f"{name}_weights"] = proc.weights
        payload[f"{name}_n_gen"] = np.array([proc.n_gen], dtype=np.int64)
        payload[f"{name}_n_csv_events"] = np.array([proc.n_csv_events], dtype=np.int64)

    np.savez(cache_path, **payload)
    return processes


def build_splits(
    processes: dict[str, ProcessData],
    cfg: DataConfig,
) -> tuple[dict[str, SplitDataset], FeatureStats]:
    """Split each process into disjoint train_s1/train_s3/val/test pools with compensated weights.

    Returns ``(splits, feature_stats)``: ``splits`` maps split name -> ``SplitDataset``; the
    ``FeatureStats`` used to standardise every pool are fit on train_s1 + train_s3 only. Weights in
    each pool are scaled by ``n_process / n_pool`` so pool yields equal the full-sample yield.
    """
    cfg.validate()
    rng = np.random.default_rng(cfg.split_seed)

    split_names = ("train_s1", "train_s3", "val", "test")
    split_indices: dict[str, dict[str, np.ndarray]] = {s: {} for s in split_names}

    for name, proc in processes.items():
        n = proc.num_events
        perm = rng.permutation(n)
        n_s1 = max(1, int(round(cfg.stage1_train_frac * n)))
        n_s3 = max(1, int(round(cfg.stage3_train_frac * n)))
        n_val = max(1, int(round(cfg.val_frac * n)))
        n_test = n - n_s1 - n_s3 - n_val
        if n_test < 1:
            n_s1 = max(1, n_s1 - 1)
            n_test = n - n_s1 - n_s3 - n_val

        split_indices["train_s1"][name] = perm[:n_s1]
        split_indices["train_s3"][name] = perm[n_s1 : n_s1 + n_s3]
        split_indices["val"][name] = perm[n_s1 + n_s3 : n_s1 + n_s3 + n_val]
        split_indices["test"][name] = perm[n_s1 + n_s3 + n_val :]

    response = DetectorResponse() if cfg.detector_smearing else None
    if response is not None:  # one fixed reconstructed-level realisation per event, before splitting
        smeared = {}
        for name, proc in processes.items():
            ev, ok = response.apply(EventBatch(proc.raw_jets, proc.jet_mask, proc.evt_invariants), response.rng_for(name))
            smeared[name] = replace(proc, raw_jets=ev.raw_jets, evt_invariants=ev.invariants, weights=proc.weights * ok[:, None])
        processes = smeared

    # Fit the featurizer strictly on training pools (train_s1 + train_s3)
    train = EventBatch.concat([
        EventBatch(proc.raw_jets[idx], proc.jet_mask[idx], proc.evt_invariants[idx])
        for name, proc in processes.items()
        for idx in [np.concatenate([split_indices["train_s1"][name], split_indices["train_s3"][name]])]
    ])
    stats = EventFeaturizer.fit(train, cfg.input_features, response=response)
    del train

    splits: dict[str, SplitDataset] = {}
    for split_name in split_names:
        pools: dict[str, SplitProcessPool] = {}
        for name, proc in processes.items():
            idx = split_indices[split_name][name]
            comp = float(proc.num_events) / float(len(idx))
            events = EventBatch(proc.raw_jets[idx], proc.jet_mask[idx], proc.evt_invariants[idx])
            jf, jm, ef = stats(events)
            pools[name] = SplitProcessPool(
                name=name,
                jet_features=jf,
                jet_mask=jm,
                evt_features=ef,
                raw_jets=events.raw_jets,
                weights=(proc.weights[idx] * comp).astype(np.float64),
                invariants=events.invariants,
                featurizer=stats,
            )
        splits[split_name] = SplitDataset(
            split_name=split_name,
            processes=pools,
            backgrounds=cfg.backgrounds,
            signal=cfg.signal,
        )

    return splits, stats
