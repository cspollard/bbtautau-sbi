
source setup.sh

for f in HH higgs # top ZH DYbb
do
  source runPythiaRivet.sh $f &
done
wait
