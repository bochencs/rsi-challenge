#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mode=${1:-help}
if [[ $# -gt 0 ]]; then shift; fi
case "$mode" in
  effort)
    for level in low medium high xhigh; do
      python3 run.py "${GROUP:-P20}" -a codex --effort "$level" "$@"
    done ;;
  time)
    for seconds in 600 1800 3600; do
      python3 run.py "${GROUP:-C6}" --seconds "$seconds" "$@"
    done ;;
  turns)
    for turns in 8 16; do
      python3 run.py "${GROUP:-C6}" -a claude-code --turns "$turns" "$@"
    done ;;
  budget)
    for usd in 1 5; do
      python3 run.py "${GROUP:-C6}" -a claude-code --budget-usd "$usd" "$@"
    done ;;
  repeats) python3 run.py "${GROUP:-C6}" -k 16 "$@" ;;
  ood) python3 run.py "${GROUP:-OOD7}" -k 3 "$@" ;;
  *) echo "Usage: $0 {effort|time|turns|budget|repeats|ood} -m PROVIDER/MODEL [--dry-run]" >&2; exit 2 ;;
esac
