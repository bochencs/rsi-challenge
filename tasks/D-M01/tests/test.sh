#!/bin/sh
set -eu
cd /tests
exec /opt/venv/bin/python -I /tests/verify.py --submission /submission
