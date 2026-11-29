# Environment for the generation chain (MadGraph, Pythia 8, Rivet, YODA). Paths are machine
# specific: edit MGPATH / RIVETPATH / PYTHIAPATH for another machine. Also sets the macOS SDK
# variables needed to link MadLoop (gfortran -lc++) and RIVET_ANALYSIS_PATH=$PWD.
# Usage:  cd rivet && source setup.sh      (sourced by build.sh and run.sh)
export MGPATH=$HOME/Physics/mg5amcnlo-3.6.4
export RIVETPATH=$HOME/Physics/MCs
export PYTHIAPATH=$HOME/Physics/MCs/pythia8318
export RIVET_ANALYSIS_PATH=$PWD
export SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk
export MACOSX_DEPLOYMENT_TARGET=15.0
export CPLUS_INCLUDE_PATH="$SDKROOT/usr/include/c++/v1${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
export LIBRARY_PATH="$SDKROOT/usr/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"

source $RIVETPATH/venv/rivetenv.sh
source $RIVETPATH/venv/yodaenv.sh
