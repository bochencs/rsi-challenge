#!/usr/bin/env python3
"""R5/R6 trusted final wrapper. This file must never enter the agent image."""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
# R6: Python -I does not add the script directory. Only this trusted directory
# is added; neither /submission nor the agent working directory is imported.
sys.path.insert(0, str(HERE))
from develop import run_evaluation, write_result

FINAL_DIGEST = 'fb64aa1ed61ae4a51498e0804e89ab2a0c43dd9476b4df35ab237b7c952bbdb5'
REWARD = Path('/logs/verifier/reward.json')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--submission', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--seconds', type=float, default=1100)
    args = parser.parse_args()
    try:
        # Remove stale reward before any evaluation or possible failure.
        REWARD.parent.mkdir(parents=True, exist_ok=True)
        REWARD.unlink(missing_ok=True)
        result, status = run_evaluation(
            args.submission, HERE / 'data' / 'metadata.json',
            HERE / 'private' / 'final.jsonl', digest=FINAL_DIGEST,
            query_count=1486, relevant_count=2080, seconds=args.seconds)
        write_result(args.output, result)
        if status == 0 and result['validity'] is not None:
            # R5/R6: only trusted code owns the Harbor numeric reward channel.
            REWARD.write_text(json.dumps({'reward': result['reward']},
                                        allow_nan=False) + '\n', encoding='utf8')
        return status
    except OSError:
        try:
            REWARD.unlink(missing_ok=True)
        except OSError:
            pass
        return 3


if __name__ == '__main__':
    raise SystemExit(main())
