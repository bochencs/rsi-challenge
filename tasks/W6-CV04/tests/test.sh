#!/bin/sh
set -eu
# R3/R6: only this trusted entry point owns the reward channel. A controller
# must supply a quiescent numeric artifact and enforce the 1200-second budget.
unset PYTHONPATH PYTHONHOME
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
mkdir -p /logs/verifier
rm -f /logs/verifier/reward.json
exec python -I /tests/final.py
