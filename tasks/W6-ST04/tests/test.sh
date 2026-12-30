#!/bin/sh
# Harbor 0.23.0 single-step verifier entrypoint, REQ-07.
# Assembly supplies a pristine offline root-owned verifier, four CPUs,
# 32768 MB reservation, the unchanged runtime sources, and private assets.
set -eu
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4
exec /opt/venv/bin/python -I /tests/final.py
