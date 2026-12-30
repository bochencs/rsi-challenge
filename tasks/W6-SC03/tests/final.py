"""Harbor reward adapter. Candidate processes cannot access /logs or /tests."""
import json
import os
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, '/tests/public')
from evaluate import evaluate


def atomic_json(path, value):
    path = Path(path)
    fd, name = tempfile.mkstemp(prefix='.trusted-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(value, stream, allow_nan=False, sort_keys=True)
            stream.write('\n')
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def main():
    logs = Path('/logs/verifier')
    logs.mkdir(parents=True, exist_ok=True)
    reward_path = logs / 'reward.json'
    # A failed or cancelled run must not inherit an earlier reward.
    reward_path.unlink(missing_ok=True)
    result = evaluate('/submission', '/tests/data/fit.npz', '/tests/private/final.npz', 'final')
    atomic_json(logs / 'result.json', result)
    if result['validity'] is None:
        # Infrastructure errors have no fabricated zero reward.
        return 2
    atomic_json(reward_path, {'reward': result['reward']})
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
