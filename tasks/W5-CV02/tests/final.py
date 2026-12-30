"""Trusted Harbor 0.23 single-step adapter. Candidate cannot see /logs."""
import json
import os
from pathlib import Path
import sys


def atomic_json(path, document):
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w') as stream:
        json.dump(document, stream, allow_nan=False, sort_keys=True)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def main():
    sys.path.insert(0, '/tests/public')
    try:
        from evaluate import evaluate
        result = evaluate('/submission', '/tests/data/fit.npz',
                          '/tests/private/final.npz', '/tests/private/episodes.json', 'final')
    except Exception:
        result = {'task_id': 'W5-CV02', 'evaluation': 'final', 'validity': None,
                  'failure_category': 'infrastructure_error', 'reward': None,
                  'metrics': None, 'artifact_identity': None,
                  'execution_evidence': {'adapter_completed': False}}
    destination = Path('/logs/verifier')
    destination.mkdir(parents=True, exist_ok=True)
    atomic_json(destination / 'result.json', result)
    # Harbor adapter: raw foreground IoU, no baseline subtraction or clipping.
    # Infrastructure failure is null, never a fabricated zero observation.
    atomic_json(destination / 'reward.json', {'reward': result['reward']})
    print(json.dumps(result, allow_nan=False, sort_keys=True))
    return 2 if result['validity'] is None else 0


if __name__ == '__main__':
    raise SystemExit(main())
