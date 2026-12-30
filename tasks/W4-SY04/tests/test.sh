#!/usr/bin/env bash
set -u
mkdir -p /logs/verifier
# A timeout bounds the provisional direct run, not the candidate's privileges.
# No output from the candidate is parsed as a score or execution receipt.
set +e
timeout --signal=TERM --kill-after=10s 1740s python /tests/score.py "$@"
status=$?
set -e
if [ "$status" -eq 124 ] || [ "$status" -eq 137 ]; then
    python /tests/score.py --infrastructure-failure timeout
elif [ "$status" -ne 0 ]; then
    python /tests/score.py --infrastructure-failure process_failure
fi
