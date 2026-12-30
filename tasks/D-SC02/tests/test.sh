#!/bin/sh
# R6: one Harbor verifier invocation; no installs, downloads, or nested containers.
set -eu
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8
export NUMEXPR_NUM_THREADS=8
export BLIS_NUM_THREADS=8
export PYTHONDONTWRITEBYTECODE=1
exec python /tests/score.py "$@"
