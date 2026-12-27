#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR="$PWD/logs" TMPDIR="$PWD/logs"
py=${PYTHON:-python3}
stage() { echo "$PWD $*"; "$py" -u "scripts/$1.py" "${@:2}"; }
mkdir -p logs results V3/results V3/logs
case "${1:-simulation}" in
simulation)
 stage dynamics
 cp results/roots.csv V3/results/
 (cd V3; stage simulate formal; for s in double polish enclosure finite; do stage "$s"; done)
 cp V3/results/formal_{epsilon,sim}.csv results/
 ;;
empirical)
 test -f results/formal_epsilon.csv && test -f raw/pds.json || { echo 'Run simulation and obtain both datasets first'; exit 1; }
 test ! -e results/prediction.lock || { echo 'Use a clean copy for a new empirical replay'; exit 1; }
 stage audit
 for c in H P; do stage features "$c" inputs; stage predict "$c"; done
 stage freeze
 for c in H P; do stage features "$c" sealed; stage evaluate "$c"; done
 stage kinematics
 stage bounds
 cp results/{opposite,kin_subject,Hmt_paired,Pmt_paired,Hevaluation,Pevaluation}.csv raw/pds.json V3/results/
 "$py" -c 'import hashlib,pathlib;print("pds.json",hashlib.sha256(pathlib.Path("raw/pds.json").read_bytes()).hexdigest())' >results/raw_source_hashes.tsv
 (cd V3; for s in motion refine search comparisons baseline channels compatibility shared; do stage "$s"; done; stage audit3 --raw)
 "$py" V5/numeric/check.py
 ;;
figures)
 cd V3
 export PYTHONPATH="$PWD/scripts"
 "$py" ../V5/graphics/figures.py
 "$py" ../V5/graphics/figures.py kin
 ;;
*) exit 2;;
esac
