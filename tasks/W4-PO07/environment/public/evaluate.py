"""Public development evaluator; never reads the private final split."""
import argparse
import json
from pathlib import Path
import sys

PUBLIC = Path(__file__).resolve().parent
sys.path.insert(0, str(PUBLIC))
from scoring import evaluate, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--submission', required=True)
    parser.add_argument('--suite', required=True, choices=['dev'])
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    # REQ-06: deployment locations are fixed, not candidate-controlled flags.
    result = evaluate(args.submission, '/task/data/dev.jsonl', '/task/model', PUBLIC / 'model_runtime.py', 'dev')
    write_json(args.output, result)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0 if result['validity'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
