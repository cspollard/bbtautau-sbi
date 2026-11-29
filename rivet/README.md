# `rivet/` — event generation chain

This directory produces the per-process CSV files read by `inference/pairs_bbtautau/data.py`. The chain is MadGraph5_aMC@NLO (parton-level LHE events) -> Pythia 8 (`main144`, with the Rivet plugin) -> the custom Rivet analysis `tautaujets` (`tautaujets.cc`), which writes jets to CSV. Only the files listed below are tracked in git; generated outputs (`*.csv`, `*.csv.meta`, `*.yoda`, logs, process directories such as `top/`, `DYbb/`, `ZH/`, the `*_rN.cmnd` / `<name>.cmnd` run cards, `RivetAnalysis.so`) are untracked.

## Scripts

- `setup.sh` — environment. Exports `MGPATH` (`$HOME/Physics/mg5amcnlo-3.6.4`), `RIVETPATH` (`$HOME/Physics/MCs`), `PYTHIAPATH` (`$HOME/Physics/MCs/pythia8318`), `RIVET_ANALYSIS_PATH=$PWD`, macOS SDK variables (`SDKROOT`, `CPLUS_INCLUDE_PATH`, `LIBRARY_PATH`, so `gfortran` can link `-lc++` for MadLoop), and sources the Rivet and YODA virtualenv scripts under `$RIVETPATH/venv/`. Paths are machine-specific and hard-coded; edit them for another machine.
- `runMG.sh` — runs `mg5_aMC -f <name>.MG` for each process in its loop (currently `higgs HH`; `top ZH DYbb` are commented out) and logs to `<name>.logMG`.
- `build.sh` — `source setup.sh`, then `rivet-build tautaujets.cc` (produces `RivetAnalysis.so` in this directory).
- `runPythiaRivet.sh <name> [nominal_kl]` — takes the MadGraph output directory name (`$1`) and, for HH samples, the nominal $\kappa_\lambda$ the sample was generated at (`$2`, default `1`). Uses `<name>/Events/run_01` (or `run_01_decayed_1` if MadSpin was run), gunzips `unweighted_events.lhe.gz` if needed, writes `<name>.cmnd` (Rivet analysis `tautaujets:csvname=<name>.csv:weighted=<true|false>:nominalkl=<nominal_kl>`, `Beams:frameType = 4`, `Beams:LHEF = ...`) and runs `main144 -n 9999999 -l -c rivet.cmnd -c <name>.cmnd -o <name>`. `weighted=true` is set for every process whose name starts with `HH` (e.g. `HH`, `HH-kl5`), so the CSV gets one named weight column per $\kappa_\lambda$ point. Example: `source runPythiaRivet.sh HH-kl5 5`.
- `run.sh` — `source setup.sh`, then runs `runPythiaRivet.sh` in the background for each of `HH higgs` (`top ZH DYbb` are commented out) and waits.

## Cards

- MadGraph (`*.MG`):
  - `top.MG` — `p p > ta+ ta- vt vt~ b b~ / a z h`, `nevents 500000`, `mmbb 50`, `mmll 50`, `etab 2.7`, `ptb 10`.
  - `DYbb.MG` — `p p > ta+ ta- b b~ / h t t~`, four launches of 1,000,000 events (`iseed 201`-`204`) with `mmbb 65`, `mmll 50`, `etab 2.7`, `ptb 15`, `drbb 0.3`, `drbl 0.3`.
  - `ZH.MG` — `p p > z h > ta+ ta- b b~`, `nevents 100000`.
  - `higgs.MG` — `p p > h b b~ / z , h > ta+ ta-`, `nevents 500000`.
  - `HH.MG` — loop-induced `g g > h h QED<=2 [noborn=QCD]` with the `loop_sm_hh` model, output directory `HH`, MadSpin + reweighting enabled, `nevents 500000`, `BSMINPUTS 1 1.0` ($\kappa_\lambda = 1$). It copies `HH_reweight_card.dat` and `HH_madspin_card.dat` into the process `Cards/`. **TODO: these two cards are not tracked in git and are missing from the working tree; locate them (they were previously named `HH-rw_reweight_card.dat` / `HH-rw_madspin_card.dat`) or recreate them (reweight to `kl0`, `kl2`, ...; MadSpin with `set spinmode none` and the $h \to \tau\tau$ / $h \to b\bar b$ decays), then commit them.**
  - `ystarll.MG` — `p p > l+ l- / z t t~`, `nevents 500000` (Drell-Yan; not used by the inference code).
  - An untracked `HH-kl5.MG` (+ `HH-kl5_reweight_card.dat`) may be present for a $\kappa_\lambda = 5$ anchor sample (it also uses `HH_madspin_card.dat`); see [../MCPlan.md](../MCPlan.md).
- Pythia / Rivet (`*.cmnd`):
  - `rivet.cmnd` — shared settings: Rivet plugin hook (`Init:plugins = {libpythia8rivet.so::RivetHooks}`), HepMC/ROOT output off, log on, printing options.
  - `hadronic_tau.cmnd` — forces hadronic $\tau$ decays (`15:2:onMode = off`, `15:3:onMode = off`); documented BR$^2 = 0.4219926$. It is not referenced by the tracked scripts; to use it, add `-c hadronic_tau.cmnd` to the `main144` call and set the `weightscale` analysis option accordingly.

## `tautaujets.cc` (Rivet analysis)

- Particle-level jets: anti-$k_T$ $R = 0.4$ on visible final-state particles ($|\eta| < 5$) with dressed prompt electrons/muons ($p_T > 25$ GeV, $|\eta| < 2.5$) vetoed; jets are kept if $p_T > 20$ GeV and $|\eta| < 2.5$. Per jet: `btagged` (`bTagged()`), `ctagged`, `tautagged` (`!btag && tauTagged()`).
- **Preselection:** events with fewer than 4 jets, fewer than 2 $b$-tagged jets, or fewer than 2 $\tau$-tagged jets are skipped (no rows written). Skipped events still increment the event counter.
- Options: `csvname` (required), `weighted` (`true` for reweighted HH samples), `nominalkl` (nominal $\kappa_\lambda$ of the sample, default `1`; names the nominal weight column), `weightscale` (default `1.0`, multiplies every weight column).
- **CSV format:** one row per jet: `eventnumber,btagged,ctagged,tautagged,px,py,pz,<weight columns>`. Unweighted samples have a single `weight_nom` (HepMC weight 0, the sample cross section in pb as written by the generator chain, times `weightscale`). Weighted samples name every weight column from the HepMC weight names, written on the first event: `weight_kl<nominalkl>` for HepMC weight 0, then `weight_<name>` for every other weight whose name starts with `kl` (the MadGraph `--rwgt_name`s, e.g. `weight_kl0`, `weight_kl2`, `weight_kl10`). Nothing depends on the order of the reweighting launches. `data.py` selects columns by these names (see [../inference/README.md](../inference/README.md)). Files written before this change have the fixed header `weight_nom,weight_kl0,weight_kl2` (weights 0, 1, 2); `data.py` reads it with `weight_nom` taken as $\kappa_\lambda = 1$, which is **wrong for the existing `HH-kl5.csv`** (nominal $\kappa_\lambda = 5$): regenerate it before use.
- **`.meta` file:** in `finalize()` the analysis writes `<csvname>.meta` with `n_gen=<number of events processed, including rejected ones>`. `inference/pairs_bbtautau/data.py` reads this and normalizes yields as $\mathcal{L}\,\sigma / n_{\text{gen}}$. Current `n_gen` values: `top` 4,000,000; `DYbb` 4,000,000; `HH` 500,000; `HH-kl5` 500,000; `higgs` 500,000; `ZH` 100,000 (from the untracked `*.csv.meta` files in this directory).

## Typical sequence

```bash
cd rivet
source setup.sh && bash build.sh      # build RivetAnalysis.so (build.sh itself sources setup.sh)
source setup.sh && bash runMG.sh      # MadGraph (edit the process list in runMG.sh)
source run.sh                         # Pythia + Rivet -> <name>.csv, <name>.csv.meta, <name>.yoda
# then copy/symlink <name>.csv(+.meta) into ../inference/ (the pipeline reads HH.csv as the signal)
```

The exact invocation style (`source` vs `bash`) is not documented in the scripts; `runPythiaRivet.sh` is written to be `source`d with the process name as `$1`.
