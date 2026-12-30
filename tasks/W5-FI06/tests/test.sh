#!/bin/sh
# Harbor 0.23.0 single-step trusted verifier entrypoint (REQ-07).
# The caller supplies the existing supported offline CPU scaffold.
set -eu
exec /opt/venv/bin/python /tests/final.py
