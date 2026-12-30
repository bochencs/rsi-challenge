#!/bin/sh
# REQ-07: Harbor 0.23.0 single-step verifier entry point.
set -eu
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4
export VECLIB_MAXIMUM_THREADS=4
export PYTHONNOUSERSITE=1
mkdir -p /logs/verifier
rm -f /logs/verifier/reward.json /logs/verifier/reward.json.tmp
exec python -I /tests/final.py
