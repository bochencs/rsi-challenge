#!/bin/sh
set -eu
# Harbor 0.23 single-step verifier. Only this trusted parent writes reward.json.
exec /opt/venv/bin/python -I /tests/final.py
