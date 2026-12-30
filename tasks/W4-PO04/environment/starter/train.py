"""Runnable, genuine conservative-DPO starter for W4-PO04.

Requires the host-provisioned pinned dependencies documented in model_runtime.
The default run trains the fresh locked base on all 512 noisy preferences and
64 public clean calibration pairs. It exports only the two legal numeric
adapter files. No training occurs on import.
"""

import argparse
import json
import sys

sys.path.insert(0, '/task/public')
from model_runtime import train_dpo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', default='/task/data/train.jsonl')
    parser.add_argument('--calibration', default='/task/data/calibration.jsonl')
    parser.add_argument('--model', default='/task/model')
    parser.add_argument('--output', default='/submission')
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--rank', type=int, default=8)
    parser.add_argument('--alpha', type=float, default=16)
    parser.add_argument('--seed', type=int, default=1729)
    args = parser.parse_args()
    result = train_dpo(args.train, args.calibration, args.output, args.model,
                       epochs=args.epochs, rank=args.rank, alpha=args.alpha, seed=args.seed)
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
