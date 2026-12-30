#!/bin/sh
set -eu
# REQ-07: trusted fixed inference only; no submission executable is launched.
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
cd /opt/verifier
exec python -I /opt/verifier/final.py
