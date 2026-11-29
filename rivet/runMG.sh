# Generate parton-level events with MadGraph5_aMC@NLO for each process card <name>.MG in the loop below
# (currently higgs and HH; add top ZH DYbb as needed). Logs go to <name>.logMG.
# Usage:  cd rivet && source setup.sh && bash runMG.sh      (needs $MGPATH from setup.sh)
# Output: MadGraph process directories <name>/ (consumed by runPythiaRivet.sh).
PATH="$PWD/../inference/venv/bin:$PATH"
for f in higgs HH # top ZH DYbb
  do python3 $MGPATH/bin/mg5_aMC -f $f.MG 2>&1 | tee $f.logMG
done
