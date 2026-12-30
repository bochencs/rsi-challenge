"""R3-R6: trusted final numeric-checkpoint verifier, never imports submission code."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent/'public'))
from evaluate import run, write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--submission', default='/submission')
    p.add_argument('--model-dir', default='/tests/model')
    p.add_argument('--data-root', default='/tests/private')
    p.add_argument('--output', default='/logs/verifier/result.json')
    p.add_argument('--author-audit', default=None,
                   help='Optional root-only author output, never transferred to the agent')
    a = p.parse_args()
    os.umask(0o077)
    reward_path = Path('/logs/verifier/reward.json')
    reward_path.unlink(missing_ok=True)
    result = run(a.submission, a.model_dir, a.data_root, 'final', a.author_audit)
    write_json(a.output, result)
    if result['reward'] is None:
        # Infrastructure failure is represented by a failed verifier and no
        # reward file, not by a fabricated numeric training observation.
        return 2
    write_json(reward_path, {'reward': result['reward']})
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
