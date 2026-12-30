#!/bin/sh
# R6: trusted single-step entry point; no submission commands are invoked.
set -eu
umask 077
mkdir -p /logs/verifier
rm -f /logs/verifier/reward.json /logs/verifier/reward.json.tmp /logs/verifier/result.json /logs/verifier/result.json.tmp
exec python3 -I /tests/grade.py
