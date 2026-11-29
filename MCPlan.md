# MC Generation Plan for `bbtautau-sbi`

## Context & Statistical Targets

- **Target luminosity:** $L = 100\text{ fb}^{-1}$ (with planned checks at $L = 300\text{ fb}^{-1}$).
- **Split structure:** Each MC sample is split 4 ways (`35% / 25% / 20% / 20%` for `train_s1 / train_s3 / val / test`), so each `20%` evaluation split has $0.20 \times L_{\text{eff, total}}$.
- **Target effective luminosity:** $L_{\text{eff, split}} \ge 5 \times L$ (minimum $2 \times L$ for $300\text{ fb}^{-1}$ checks), corresponding to:
  - $L = 100\text{ fb}^{-1}$: $L_{\text{eff, total}} \ge 2{,}500\text{ fb}^{-1}$
  - $L = 300\text{ fb}^{-1}$: $L_{\text{eff, total}} \ge 7{,}500\text{ fb}^{-1}$ (or $\ge 3{,}000\text{ fb}^{-1}$ at $2\times L$)

### Current Status (after offline `2b + 2tau` + mass-window selection)

> **Update.** The table below is a snapshot from an earlier cache (2.5M `top`). The current `n_gen` values in `rivet/*.csv.meta` are: `top` 4,000,000; `DYbb` 4,000,000; `HH` 500,000 (and an untracked `HH-kl5` run, 500,000); `higgs` 500,000; `ZH` 100,000. `Selected`, yields and $L_{\text{eff}}$ in the table have not been recomputed for these counts (`run_pipeline.py` prints per-process `n_gen`, selected counts and yields at start-up). The tracked `rivet/DYbb.MG` is the tightened-cut card (see item 3 below), and `ZH` has reached the 100k planned below.

| Sample | Generated | Selected | Yield ($100\text{ fb}^{-1}$) | $L_{\text{eff, total}}$ | Target ($100\text{ fb}^{-1}$, $5\times L$) | Target ($300\text{ fb}^{-1}$, $5\times L$ / $2\times L$) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `top` | 2,500,000 | 72,653 | 10,571.8 | $687.2\text{ fb}^{-1}$ | ~9–10M total | ~27M / ~11M |
| `DYbb` | 500,000 | 8,395 | 6,057.0 | $138.6\text{ fb}^{-1}$ | ~9M total | ~27M / ~11M |
| `ZH` | 4,659 | 385 | 97.5 | $395.0\text{ fb}^{-1}$ | ~30k total | ~90k–100k |
| `higgs` | 500,000 | 9,329 | 6.06 | $154{,}024\text{ fb}^{-1}$ | Sufficient | Sufficient |
| `HH` ($\kappa_\lambda=1$) | 500,000 | 61,406 | 9.33 (LO) / ~28 ($K=3$) | $658{,}020\text{ fb}^{-1}$ (SM) | Sufficient at SM | Add $\kappa_\lambda=5$ anchor for tail |

> **Note on `HH` high-$\kappa_\lambda$ tail:** Reweighting from $\kappa_\lambda=1$ to $\kappa_\lambda=+5, +10$ gives $w_{\text{CV}} = 6.5, 4.7$, dropping $L_{\text{eff, total}}$ to $2{,}037\text{ fb}^{-1}$ at $\kappa_\lambda=+10, \mu_{HH}=1$ ($41\text{ fb}^{-1}$ per 20% split at $\mu_{HH}=10$, and $3\times$ lower with $K=3$).

---

## Optimization Strategy (Before Running Large Batches)

### 1. Upstream Preselection in `rivet/tautaujets.cc` (~30× Smaller CSVs) — DONE
Without preselection, 27M `top` events produce ~`4.6 GB` of CSVs (and 27M `DYbb` is comparable).
- **Implemented:** `tautaujets.cc` requires `jets.size() >= 4`, `n_b >= 2`, and `n_tau >= 2` (counting `!btag && tauTagged()`) before writing rows to the CSV.
- **Critical normalization requirement:** `weight_nom` in `tautaujets.cc` is the sample cross section $\sigma$ (in pb), and downstream code normalizes by $N_{\text{gen}}$. If rejected events are skipped in `tautaujets.cc`, `len(unique(eventnumber))` will equal $N_{\text{selected}}$ instead of $N_{\text{gen}}$. **Implemented:** `tautaujets.cc` counts every event (including rejected ones) and writes `n_gen=<count>` to `<csv>.meta` in `finalize()`; `inference/pairs_bbtautau/data.py` reads that `n_gen=` line (falling back to `max(eventnumber)+1` only if no `.meta` file exists) and uses it in $\mathcal{L} \cdot \sigma / N_{\text{gen}}$.

### 2. Force Hadronic $\tau$ Decays in Pythia for `top` & `DYbb` (2.4× Speedup)
Inclusive $\tau$ decays have $\text{BR}(\tau \to \text{hadrons}) \approx 64.8\%$, so **58%** of $\tau^+\tau^-$ events contain at least one leptonic $\tau \to e/\mu$ and are discarded by `n_tau == 2` downstream.
- Disabling leptonic $\tau$ decays in Pythia (and scaling `weight_nom` by $\text{BR}(\tau \to \text{hadrons})^2 \approx 0.420$) yields **2.4× more selected events per CPU-hour**:
  - $100\text{ fb}^{-1}$ ($5\times L$): **~4M** hadronic-$\tau$ events each for `top` and `DYbb` (instead of ~9–10M).
  - $300\text{ fb}^{-1}$ ($5\times L$): **~11M** hadronic-$\tau$ events each (instead of ~27M).
- *(Skip this only if studying $\tau \to \ell$ fake-tau backgrounds.)*
- Status: `rivet/hadronic_tau.cmnd` exists (disables $\tau \to e/\mu$), but the tracked scripts (`runPythiaRivet.sh`) do not pass it to `main144`, and the `BR^2` rescaling of `weight_nom` (`weightscale` option of `tautaujets`) must be applied by hand. The current `top`/`DYbb` samples should be checked before assuming it was used.

### 3. Generator-Level Cuts for `DYbb` (2–3× Selection Boost)
`DYbb` currently has only **1.68%** offline selection efficiency (`8,395 / 500,000`) due to soft/collinear $g \to b\bar{b}$ (`ptb 10`, `mmbb 50`, `drbb 0`, `drbl 0`).
- Status: the tracked `rivet/DYbb.MG` already contains these tightened cuts (`ptb 15`, `mmbb 65`, `drbb 0.3`, `drbl 0.3`) in four 1M-event launches (`iseed 201`-`204`).
- If generating a **fresh** `DYbb` sample (not appending to the existing 500k), tighten `rivet/DYbb.MG` to:
  - `ptb 15` (offline jet $p_T > 20\text{ GeV}$)
  - `mmbb 65` (offline $75 < m_{bb} < 150\text{ GeV}$)
  - `drbb 0.3`, `drbl 0.3` (offline anti-$k_T$ $R = 0.4$ resolved jets)
- If **appending** to the existing `500k` `DYbb.csv`, keep the original `DYbb.MG` cuts so all batches share the exact same fiducial cross section.

### 4. Dedicated `HH` Sample at $\kappa_\lambda = 5$
- Status: `rivet/HH-kl5.MG` and `rivet/HH-kl5_reweight_card.dat` exist in the working tree but are **untracked**; the card reweights to `kl0`, `kl2`, `kl1`, `kl10` (in that order) and `HH-kl5.csv`/`.meta` (500k) have been produced. The existing `HH-kl5.csv` was written with the old fixed header (`weight_nom,weight_kl0,weight_kl2`, where `weight_nom` is actually $\kappa_\lambda=5$), so `data.py` would misread it as a $\kappa_\lambda=1$ sample: regenerate it with `source runPythiaRivet.sh HH-kl5 5`, which now writes named columns (`weight_kl5, weight_kl0, weight_kl2, weight_kl1, weight_kl10`) that `data.py` maps onto its internal basis by name.
Instead of generating 2–4× more events at $\kappa_\lambda = 1$, generate a **500k-event `HH` sample anchored at $\kappa_\lambda = 5$** (`set BSMINPUTS 1 5.0` in `loop_sm_hh`) and reweight to $\kappa_\lambda \in \{0, 1, 2, 10\}$.
- Directly populates the high-$m_{HH}$ / high-$\kappa_\lambda$ phase space with much lower weight variance than $\kappa_\lambda=1$ reweighting alone.
- Combine with the existing $\kappa_\lambda=1$ sample using inverse-variance / cross-section-weighted mixing.

---

## Execution Plan (Ordered by Priority)

Split MadGraph runs into batches of $\le 500\text{k}$–$1\text{M}$ events (MG5 caps `nevents` at $1{,}000{,}000$ per `launch`, and batching enables parallel Pythia+Rivet `main144` execution across all available CPU cores).

1. **`ZH` (100k events)** — *Quick win (~10–15 min on 6 cores, faster on beefier hardware)*
   - Run `rivet/ZH.MG` with `nevents 100000` (covers both $100$ and $300\text{ fb}^{-1}$).
2. **`tautaujets.cc` + `.meta` reading in `data.py`** — DONE
   - Upstream `>= 4 jets, >= 2 b, >= 2 tau` preselection and explicit `n_gen` metadata tracking are implemented.
   - Optionally add hadronic-$\tau$ Pythia command card for `top` and `DYbb`.
3. **`DYbb` Phase 1 ($100\text{ fb}^{-1}$)**
   - Generate `+8.5M` inclusive (or `~4M` hadronic-$\tau$) events in batches of `500k`–`1M` with distinct `iseed` values.
   - Run `main144` in parallel across all performance cores, then merge with unique `eventnumber` offsets.
4. **`top` Phase 1 ($100\text{ fb}^{-1}$)**
   - Generate `+7M` inclusive (or `~3M` hadronic-$\tau$) additional events on top of the existing `2.5M` events (`rivet/top.csv`), using `rivet/top.MG` as a template (it is currently set for `nevents 500000`; there is no `top_2M.MG`) with fresh `iseed` values. `top.csv.meta` now records `n_gen=4000000`.
5. **`HH` ($\kappa_\lambda = 5$ anchor, 500k events)**
   - Clone `rivet/HH.MG` with `set BSMINPUTS 1 5.0` and reweight card for `kl0`, `kl1`, `kl2`, `kl10`.
6. **`DYbb` & `top` Phase 2 ($300\text{ fb}^{-1}$)**
   - Extend both to `~11M` (minimum $2\times L$ / or full $5\times L$ if using hadronic-$\tau$ forcing) or `~27M` inclusive.

---

## Reference Benchmarks (on 8-core Apple Silicon, 6 cores used)
- **MadGraph (`top`, 6-body tree-level):** ~13–15 min per `333k` events (`~1.4M events/hr` on 6 cores).
- **MadGraph (`HH`, loop-induced + reweighting + MadSpin):** ~1.5 hr generation + ~30 min reweighting (`kl0`, `kl2`) + ~5 min MadSpin for `500k` events.
- **Pythia 8.318 + Rivet 4.1.5 (`main144`):** single-threaded, `~2,700 events/min` per core (`~1M events/hr` across 6 cores).

---

## MadGraph / Environment Notes for Reproducing `HH`

If setting up `mg5amcnlo-3.6.4` on another machine, the following fixes were required for `HH` generation, reweighting, and MadSpin to run cleanly:

1. **Python environment (`six` + `f2py`):** MadGraph requires `six`, and **reweighting requires `f2py`** (`numpy`) on `PATH` (otherwise `reweight` is marked `Not Avail.`). Run `mg5_aMC` with a Python environment that has both `six` and `f2py` (e.g., Python 3.9 + `numpy 1.26.x`).
2. **`loop_sm_hh` model + Python 3 `write_param_card.py`:** Copy the `loop_sm_hh` UFO model (which exposes $\kappa_\lambda$ as `BSMINPUTS 1`) into `$MGPATH/models/loop_sm_hh`, and replace its `write_param_card.py` with the one from `$MGPATH/models/loop_sm/write_param_card.py` (fixes `ImportError: attempted relative import with no known parent package` in Python 3).
3. **`Template/LO/Source/dsample.f` (MG5 3.6.4 Fortran `FORMAT` bug):** Lines 603–604 are missing commas between `i12` descriptors and `','` literals (`a15,i12,',',i12',',i12...`), which newer `gfortran` rejects at runtime during MadLoop survey. Add the missing commas (`',',i12,',',i12...`).
4. **Coupling-order syntax check (`acknowledged_v3.1_syntax`):** Reweighting `g g > h h QED<=2 [noborn=QCD]` requires `set acknowledged_v3.1_syntax True` (already in `rivet/HH.MG` and `rivet/HH-kl5.MG`, or run `set acknowledged_v3.1_syntax True --global` once in `mg5_aMC`).
5. **MadSpin on loop-induced `gg -> hh`:** Requires `set spinmode none` in `madspin_card.dat` (otherwise `decay_events` fails with `InvalidCmd: not supported format standalone_msP`); `rivet/HH.MG` and `rivet/HH-kl5.MG` copy `HH_madspin_card.dat` into the process `Cards/`, but that file (and `HH_reweight_card.dat`, formerly `HH-rw_*`) is **not tracked in git** and is not present in the working tree listing, so it must be recreated (`set spinmode none`, plus the $h \to \tau\tau$ / $h \to b\bar b$ decays) on a fresh checkout.
6. **macOS only:** `rivet/setup.sh` exports `SDKROOT`, `CPLUS_INCLUDE_PATH`, and `LIBRARY_PATH` so `gfortran` can resolve `-lc++` when linking MadLoop.

