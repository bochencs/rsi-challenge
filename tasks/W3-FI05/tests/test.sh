#!/bin/sh
# Harbor 0.23.0 supported single-step test entrypoint. Trusted verifier only.
set -eu
exec /opt/venv/bin/python /tests/final.py
