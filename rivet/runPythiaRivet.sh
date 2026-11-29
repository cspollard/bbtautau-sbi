# Run Pythia 8 (examples/main144 with the Rivet plugin) on one MadGraph sample and write the CSV
# with the jets per event via the tautaujets Rivet analysis.
#
# Usage:  source runPythiaRivet.sh <MG output dir name> [nominal kappa_lambda, default 1]
#   e.g.  source runPythiaRivet.sh top
#         source runPythiaRivet.sh HH-kl5 5
# Needs:  `source setup.sh` (PYTHIAPATH etc.), RivetAnalysis.so (build.sh), shared settings in rivet.cmnd,
#         and <name>/Events/run_01 (or run_01_decayed_1 if MadSpin was run) with unweighted_events.lhe[.gz].
# Writes: <name>.cmnd, <name>.csv, <name>.csv.meta (n_gen=), <name>.yoda.
# Names starting with HH are run with weighted=true: the CSV then has one weight_kl<x> column per
# kappa_lambda point (the nominal one named by $2, the rest from the MadGraph reweighting names).

PREFIX=$1/Events/run_01
if [[ -d "$1/Events/run_01_decayed_1" ]]
then
  PREFIX=$1/Events/run_01_decayed_1
fi
WEIGHTED="false"
NOMINALKL="${2:-1}"

if [[ "$1" == HH* ]]
then
  WEIGHTED="true"
fi


if [[ ! -f "$PREFIX/unweighted_events.lhe" && -f "$PREFIX/unweighted_events.lhe.gz" ]]
then
  gunzip -kf "$PREFIX/unweighted_events.lhe.gz"
fi

cat <<EOF > $1.cmnd
Rivet:fileName = $1.yoda
Rivet:analyses = {tautaujets:csvname=$1.csv:weighted=${WEIGHTED}:nominalkl=${NOMINALKL}}
Beams:frameType = 4
Beams:LHEF = $PREFIX/unweighted_events.lhe
EOF

$PYTHIAPATH/examples/main144 -n 9999999 -l -c rivet.cmnd -c $1.cmnd -o $1
