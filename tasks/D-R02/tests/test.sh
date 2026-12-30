#!/bin/sh
# R6: Harbor 0.23.0 single-step verifier entrypoint.
set -eu
mkdir -p /logs/verifier
rm -f /logs/verifier/reward.json /logs/verifier/result.json
exec python3 -I /tests/grade.py --submission /submission/model.npz --output /logs/verifier/result.json
