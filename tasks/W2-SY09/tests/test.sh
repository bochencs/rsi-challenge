#!/bin/sh
set -eu
mkdir -p /logs/verifier
rm -f /logs/verifier/reward.json /logs/verifier/reward.txt /logs/verifier/result.json
exec /opt/venv/bin/python -I /tests/final.py
