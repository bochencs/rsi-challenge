"""Trusted single-step final entry point. No candidate Python is imported.

The scaffold must install pristine scoring.py and model_runtime.py in
/tests/public before the candidate environment is made available.
"""
import json
from pathlib import Path
import sys

TRUSTED_PUBLIC = Path('/tests/public')
sys.path.insert(0, str(TRUSTED_PUBLIC))


def main():
    # Never leave an old valid reward behind on failure or cancellation.
    reward_path = Path('/logs/verifier/reward.json')
    reward_path.parent.mkdir(parents=True, exist_ok=True)
    reward_path.unlink(missing_ok=True)
    try:
        from scoring import evaluate, write_json
    except Exception as failure:
        result = {
            'validity': False, 'failure_category': 'infrastructure',
            'failure_requirement': 'REQ-06', 'failure_code': 'missing_pristine_scorer',
            'native_metric': {'name': 'harmonic_mean_accuracy', 'value': None, 'unit': 'fraction', 'direction': 'maximize'},
            'reward': None, 'rows': None, 'elapsed_seconds': None,
            'artifact_hash': None,
            'execution_scope': {'suite': 'final', 'candidate_code_executed': False, 'boundary': 'numeric_artifact_only'},
            'exception_type': type(failure).__name__,
        }
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        return 2
    result = evaluate('/submission', '/tests/private/final.jsonl', '/tests/model', TRUSTED_PUBLIC / 'model_runtime.py', 'final')
    write_json('/logs/verifier/result.json', result)
    # REQ-05/07: poor-but-valid scores, including zero, are published honestly.
    # Invalid artifacts and infrastructure failures do not fabricate a reward.
    if result['validity']:
        write_json(reward_path, {"reward": result["reward"]})
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0 if result['validity'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
