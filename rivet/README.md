# `rivet/` — event generation chain

Produces the per-process CSV files read by `inference/pairs_bbtautau/data.py`: MadGraph5_aMC@NLO (parton-level LHE) -> Pythia 8 (`main144` with the Rivet plugin) -> the custom Rivet analysis `tautaujets` (`tautaujets.cc`), which writes jets to CSV. Only the files below are tracked in git; generated outputs (`*.csv`, `*.csv.meta`, `*.yoda`, logs, process directories, run cards `<name>.cmnd`, `RivetAnalysis.so`) are not.

## Typical sequence

```bash
cd rivet
bash build.sh                         # build RivetAnalysis.so (sources setup.sh itself)
source setup.sh && bash runMG.sh      # MadGraph (edit the process list inside the script)
source run.sh                         # Pythia + Rivet -> <name>.csv, <name>.csv.meta, <name>.yoda
# then copy/symlink <name>.csv(+.meta) into ../inference/ (the pipeline reads HH.csv as the signal)
```

## Files

Usage, inputs and outputs of each script are in the comment at the top of the file.

| File | Role |
| :--- | :--- |
| `setup.sh` | Environment (`MGPATH`, `RIVETPATH`, `PYTHIAPATH`, macOS SDK variables). Paths are machine-specific; edit them |
| `build.sh` | `rivet-build tautaujets.cc` -> `RivetAnalysis.so` |
| `runMG.sh` | Run MadGraph for each `<name>.MG` in its loop |
| `runPythiaRivet.sh <name> [nominal_kl]` | Pythia + Rivet for one MadGraph sample; names starting with `HH` run with `weighted=true` |
| `run.sh` | Run `runPythiaRivet.sh` in parallel for the processes in its loop |
| `tautaujets.cc` | The Rivet analysis (jets, preselection, CSV and `.meta` writing; options documented in its header) |
| `rivet.cmnd` | Pythia/Rivet settings shared by all samples |
| `hadronic_tau.cmnd` | Forces hadronic tau decays (BR^2 = 0.4219926); not referenced by the scripts. To use it add `-c hadronic_tau.cmnd` to the `main144` call and set the `weightscale` option accordingly |
| `top.MG`, `DYbb.MG`, `ZH.MG`, `higgs.MG`, `HH.MG` | MadGraph cards for the five processes used by the inference code (event counts and generator cuts are in the cards) |
| `ystarll.MG` | Drell-Yan card; not used by the inference code |

An untracked `HH-kl5.MG` (+ `HH-kl5_reweight_card.dat`) may be present for a kappa_lambda = 5 anchor sample (see [`../MCPlan.md`](../MCPlan.md)); generate it with `source runPythiaRivet.sh HH-kl5 5`.

**TODO:** `HH.MG` copies `HH_reweight_card.dat` and `HH_madspin_card.dat` into the process `Cards/`, but neither is tracked or present in the working tree (previously named `HH-rw_reweight_card.dat` / `HH-rw_madspin_card.dat`). Locate or recreate them (reweight to `kl0`, `kl2`, ...; MadSpin with `set spinmode none` and the h -> tautau / h -> bb decays) and commit them.

## CSV and `.meta` format

One row per jet: `eventnumber,btagged,ctagged,tautagged,px,py,pz,<weight columns>`. Unweighted samples have one `weight_nom` column (cross section in pb). Weighted HH samples have `weight_kl<nominalkl>` (HepMC weight 0) followed by `weight_<name>` for every other weight whose name starts with `kl` (the MadGraph `--rwgt_name`s, e.g. `weight_kl0`, `weight_kl2`); nothing depends on the order of the reweighting launches. `data.py` selects columns by name. `<name>.csv.meta` contains `n_gen=<events processed, including those rejected by the preselection>`, used to normalise yields as lumi * sigma / n_gen.

Files written with the old fixed header `weight_nom,weight_kl0,weight_kl2` are read with `weight_nom` taken as kappa_lambda = 1. This is **wrong for the existing `HH-kl5.csv`** (nominal kappa_lambda = 5): regenerate it before use.
