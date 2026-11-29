# Run Pythia 8 (main144 + Rivet plugin) on the MadGraph events of each process in the loop below
# (currently HH and higgs; add top ZH DYbb as needed) in parallel, then wait.
# Usage:  cd rivet && source run.sh
# Needs: MadGraph output dirs <name>/ from runMG.sh and RivetAnalysis.so from build.sh.
# Writes (per process): <name>.cmnd, <name>.csv, <name>.csv.meta, <name>.yoda, logs.
# Copy/symlink <name>.csv (+ .csv.meta) into ../inference/ afterwards.
# For samples with a nominal kappa_lambda other than 1 (e.g. HH-kl5) call
#   source runPythiaRivet.sh HH-kl5 5
# directly instead.

source setup.sh

for f in HH higgs # top ZH DYbb
do
  source runPythiaRivet.sh $f &
done
wait
