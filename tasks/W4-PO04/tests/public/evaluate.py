"""REQ-06 public development evaluator. Never reads the private final suite."""
import argparse
import os
from pathlib import Path

# This is a public development tool, not the final trust boundary. The final
# verifier imports a separate pristine copy staged under /tests/public.
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
from scoring import evaluate, write_json_atomic


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--submission', required=True)
    parser.add_argument('--suite', required=True, choices=['dev'])
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    public_dir = Path(__file__).resolve().parent
    result = evaluate(args.submission, 'dev', '/task/model', public_dir / 'dev.jsonl')
    write_json_atomic(args.output, result)
    print(__import__('json').dumps(result, allow_nan=False, sort_keys=True))
    return 0 if result['validity'] is True else 2


if __name__ == '__main__':
    raise SystemExit(main())
