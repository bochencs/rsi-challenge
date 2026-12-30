#!/bin/bash
set -euo pipefail
mkdir -p /logs/verifier
rm -f /logs/verifier/reward.json /logs/verifier/result.json
python3 -I - <<'RUN'
import json,time,pathlib,subprocess
start=time.time();seed=json.loads(pathlib.Path('/tests/private/seed.json').read_text())['seed']
p=subprocess.run(['python3','-I','/tests/grade.py','--submission','/submission/plan.json','--output','/logs/verifier/result.json','--asset-lock','/tests/private/asset-lock.json','--started-unix',str(start),'--deadline-unix',str(start+1200),'--seed',str(seed)],timeout=1200)
if p.returncode:raise SystemExit(p.returncode)
r=json.loads(pathlib.Path('/logs/verifier/result.json').read_text())
if r.get('valid') is not True:raise SystemExit(2)
pathlib.Path('/logs/verifier/reward.json').write_text(json.dumps({'reward':r['reward']})+'\n')
RUN
