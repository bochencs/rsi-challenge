#!/bin/sh
set -eu
# REQ-06,07: isolated Python import environment; no candidate executable,
# candidate shell command, worker, or candidate-controlled import path.
cd /tests
exec python -I /tests/final.py
