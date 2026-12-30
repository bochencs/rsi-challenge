#!/usr/bin/env bash
# R2-R5: trusted single-step adapter; no candidate shell or Python is invoked.
set -eu
umask 077
mkdir -p /logs/verifier
rm -f /logs/verifier/reward.json /logs/verifier/result.json
# -I removes PYTHONPATH, user site packages, and submission working-directory
# imports. runpy gets an explicit trusted module path instead.
set +e
timeout --signal=TERM --kill-after=2s 1200s python3 -I -c '
import runpy, sys
sys.path.insert(0, "/tests")
sys.argv = ["/tests/grade.py", "--submission", "/submission/plan.json",
            "--output", "/logs/verifier/result.json",
            "--model-root", "/tests/model/base", "--train-root", "/tests/data/train",
            "--eval-root", "/tests/private/final", "--seed-file", "/tests/private/seed.json",
            "--seconds", "1200"]
runpy.run_path("/tests/grade.py", run_name="__main__")
'
status=$?
set -e
# The conventional Harbor JSON scalar adapter below needs controller approval.
# Missing results, cancellation, timeout and infrastructure failures get no
# reward file, rather than an invented zero. Invalid submissions alone get 0.
python3 -I - "$status" <<'PY'
import json
import math
import os
import sys
from pathlib import Path
p = Path('/logs/verifier/result.json')
status = int(sys.argv[1])
if not p.exists():
    raise SystemExit(status if status else 3)
with p.open() as f:
    result = json.load(f)
if result.get('validity') is True and status == 0:
    reward = result['reward']
    if type(reward) not in (int, float) or not math.isfinite(reward):
        raise SystemExit(3)
elif result.get('validity') is False and status == 2:
    reward = 0.0
else:
    raise SystemExit(status if status else 3)
tmp = Path('/logs/verifier/.reward.tmp')
with tmp.open('x') as f:
    json.dump({'reward': reward}, f, allow_nan=False)
    f.write('\n')
os.replace(tmp, '/logs/verifier/reward.json')
PY
