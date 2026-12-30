#!/bin/sh
# REQ-01/REQ-07: trusted Harbor 0.23 single-step verifier entrypoint.
set -eu
exec /opt/venv/bin/python -I /tests/final.py
