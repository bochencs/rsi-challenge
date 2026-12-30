#!/bin/sh
set -eu
# R7: one trusted parent, one fresh candidate lifecycle. No candidate shell code.
exec /opt/venv/bin/python /tests/final.py
