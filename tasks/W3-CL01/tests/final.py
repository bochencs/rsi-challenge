"""Trusted Harbor reward writer for the single-step data-only verifier."""
import json
import os
from pathlib import Path
import sys
import time

# Isolated mode excludes script/CWD imports; restore only image-owned code.
TRUSTED = Path(__file__).resolve().parent
sys.path.insert(0, str(TRUSTED))
from scorer import score_submission

LOGS = Path('/logs/verifier')


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def main():
    LOGS.mkdir(parents=True, exist_ok=True)
    reward_path = LOGS / 'reward.json'
    reward_path.unlink(missing_ok=True)
    started = time.perf_counter()
    try:
        result = score_submission()
    except KeyboardInterrupt:
        result = {'task_id': 'W3-CL01', 'valid': None,
                  'failure_category': 'cancelled', 'metrics': None, 'reward': None,
                  'requirement_ids': ['REQ-06', 'REQ-07']}
    except Exception as exc:
        result = {'task_id': 'W3-CL01', 'valid': None,
                  'failure_category': 'infrastructure_error',
                  'reason': type(exc).__name__ + ': ' + str(exc),
                  'metrics': None, 'reward': None,
                  'requirement_ids': ['REQ-02', 'REQ-06', 'REQ-07']}
    result.setdefault('execution', {})['parent_elapsed_seconds'] = time.perf_counter() - started
    write_json(LOGS / 'result.json', result)
    if result['valid'] is None:
        # No fabricated zero for missing assets, infrastructure errors or cancellation.
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        return 2
    # This is the only writer of the Harbor reward channel. Invalid artifacts earn
    # zero; valid low-quality artifacts retain their mathematical exp(-NLL).
    write_json(reward_path, {'reward': result['reward']})
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
