"""Fixed-path trusted Harbor 0.23 single-step adapter."""
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sy09_transport import run, write_result


def main():
    logs = Path('/logs/verifier')
    logs.mkdir(parents=True, exist_ok=True)
    for name in ('reward.json', 'reward.txt', 'result.json'):
        (logs / name).unlink(missing_ok=True)
    result = run('final', '/submission', paired=True)
    write_result(logs / 'result.json', result)
    if result['validity'] is True:
        reward = result['reward']
        if type(reward) not in (int, float) or not math.isfinite(reward):
            result.update(validity=None, status='infrastructure_failure', failure_category='missing_trusted_reward',
                          native_score=None, reward=None)
            write_result(logs / 'result.json', result)
            return 2
        (logs / 'reward.json').write_text(json.dumps({'reward': reward}, allow_nan=False) + '\n')
        (logs / 'reward.txt').write_text(str(reward) + '\n')
        return 0
    # Invalid and infrastructure outcomes deliberately have no numeric reward.
    return 1 if result['validity'] is False else 2


if __name__ == '__main__':
    raise SystemExit(main())
