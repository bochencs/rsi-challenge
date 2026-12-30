"""Private final entry point. Only this trusted code writes Harbor reward.

The adapter below uses a conventional scalar `reward` key. The caller supplied
no concrete reward-adapter source/schema; integration must confirm this key.
Infrastructure failures/cancellations deliberately have null, not zero, reward.
"""
from __future__ import annotations
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, '/tests/public')
from evaluate import evaluate


def atomic_json(path, value):
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8') as f:
        json.dump(value, f, sort_keys=True, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    temporary.chmod(0o600)
    os.replace(temporary, path)


def main():
    logs = Path('/logs/verifier')
    logs.mkdir(parents=True, exist_ok=True)
    logs.chmod(0o700)
    # R4/R5: /submission is a controller-owned, quiescent source snapshot.
    # The private panel stays in this parent; it is never passed to RootFactory.
    result = evaluate('/submission', '/tests/data/fit.npz',
                      '/tests/private/final.npz', mode='final', seed=913)
    if result['valid'] is True:
        reward = result['metrics']['raw_score']
    elif result['valid'] is False:
        # Invalid is separate from poor-but-valid quality. Raw score stays null.
        reward = 0.0
    else:
        reward = None
    atomic_json(logs / 'result.json', result)
    atomic_json(logs / 'reward.json', {'reward': reward})
    # Concise feedback omits file-by-file manifests and internal worker root/UID.
    print(json.dumps({k: result.get(k) for k in
                      ('task_id', 'mode', 'status', 'valid', 'failure_category',
                       'failure_requirement', 'metrics', 'data_counts')},
                     allow_nan=False, sort_keys=True))
    return 0 if result['valid'] is not None else 3


if __name__ == '__main__':
    raise SystemExit(main())
