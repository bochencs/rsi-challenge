#!/bin/sh
# Harbor 0.23.0 single-step verifier entry; trusted image supplies /tests.
# REQ-01, REQ-04, REQ-07. No candidate-supplied evaluator or reward file is used.
set -eu
exec /opt/venv/bin/python -I /tests/final.py
