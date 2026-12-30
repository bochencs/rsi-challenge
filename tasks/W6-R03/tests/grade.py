import json
import os
from pathlib import Path
import sys

# R6: Python -I excludes candidate-controlled import paths. This directory and
# its independent develop.py are baked into the trusted verifier image.
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from develop import evaluate, write_json


def main():
    output = Path('/logs/verifier')
    reward_path = output / 'reward.json'
    result_path = output / 'result.json'
    try:
        output.mkdir(parents=True, exist_ok=True)
        reward_path.unlink(missing_ok=True)
        result_path.unlink(missing_ok=True)
        result, status = evaluate('/submission/model.json', HERE / 'private' / 'final.npz', 'final')
        write_json(result_path, result)
        # R4/R6: only trusted code owns the Harbor reward channel. Audit details
        # remain in result.json; stdout carries no private per-query statistics.
        summary = {k: result[k] for k in ('task_id', 'validity', 'failure_category', 'native_metrics', 'reward', 'artifact_identity', 'execution', 'evaluated_queries')}
        print(json.dumps(summary, allow_nan=False, separators=(',', ':')), flush=True)
        if status == 0 and type(result['validity']) is bool:
            write_json(reward_path, {'reward': result['reward']})
            return 0
        return 3
    except (Exception, KeyboardInterrupt):
        try:
            reward_path.unlink(missing_ok=True)
        except OSError:
            pass
        print('R4/R6: verifier infrastructure or publication failure', file=sys.stderr)
        return 3


if __name__ == '__main__':
    raise SystemExit(main())
