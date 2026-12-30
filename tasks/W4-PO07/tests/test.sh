#!/bin/sh
# Harbor 0.23 single-step verifier. No candidate shell commands are run.
set -eu
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
exec python -I /tests/final.py
