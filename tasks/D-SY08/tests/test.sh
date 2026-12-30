#!/bin/sh
set -eu
mkdir -p /logs/verifier
python /tests/score.py --candidate /submission/candidate.py --output /logs/verifier/result.json
