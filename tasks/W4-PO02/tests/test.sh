#!/bin/sh
# Harbor 0.23 single-step trusted verifier entry point; REQ-06/07.
# This launches trusted code only, not a shell or Python file from submission.
set -eu
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
exec python -I /tests/final.py --submission /submission
