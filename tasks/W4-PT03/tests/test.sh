#!/bin/bash
# R2-R5: single trusted invocation. The controller supplies isolation and GPU.
set -euo pipefail
umask 077
mkdir -p /logs/verifier
# Do not allow stale successful output to survive a cancellation or a host kill.
rm -f /logs/verifier/reward.json /logs/verifier/result.json
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/tests
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TOKENIZERS_PARALLELISM=false
cd /tests
# No retry, fallback, alternate seed, shortened workload, or renewed deadline.
exec timeout --signal=TERM --kill-after=5s 1200s python3 -I /tests/grade.py \
  --submission /submission/plan.json \
  --output /logs/verifier/result.json \
  --model-root /tests/model/base \
  --train-root /tests/data/train \
  --eval-root /tests/private/final \
  --seed-file /tests/private/seed.json \
  --seconds1200
