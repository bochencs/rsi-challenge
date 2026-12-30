#!/bin/sh
# Harbor 0.23 single-step verifier entrypoint; the caller owns the scaffold.
set -eu
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4
export PYTHONDONTWRITEBYTECODE=1
exec /opt/venv/bin/python -I /tests/final.py
