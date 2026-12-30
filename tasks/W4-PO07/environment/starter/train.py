"""Public baseline and optional calibration SFT.

Examples:
  python /task/starter/train.py --output /submission
  python /task/starter/train.py --output /submission --finetune-epochs 1

The default exports a single numeric adapter from the three supplied sources.
Optional SFT continues that exported adapter on public calibration only.
The final grader does not import or run this script. Development evaluation:
  python /task/public/evaluate.py --submission /submission --suite dev --output /tmp/dev.json
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT / 'public'))
from model_runtime import read_adapter, save_adapter, train_sft
import torch

TASKS = ('gsm8k', 'boolq', 'sciq')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, default=TASK_ROOT / 'model')
    parser.add_argument('--adapters', type=Path, default=TASK_ROOT / 'adapters')
    parser.add_argument('--calibration', type=Path, default=TASK_ROOT / 'data/calibration.jsonl')
    parser.add_argument('--output', type=Path, default=Path('/submission'))
    parser.add_argument('--finetune-epochs', type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.finetune_epochs <= 100:
        parser.error('--finetune-epochs must be in 0..100')
    sources = [read_adapter(args.adapters / task, args.model_dir) for task in TASKS]
    rank = sum(config['rank'] for config, _ in sources)
    if rank > 32:
        raise ValueError('concatenated rank exceeds artifact contract')
    merged = {}
    for name in sources[0][1]:
        if name.endswith('.lora_A'):
            merged[name] = torch.cat([tensors[name].float() for _, tensors in sources], dim=0)
        else:
            merged[name] = torch.cat([
                tensors[name].float() * (config['alpha'] / config['rank'] / len(sources))
                for config, tensors in sources], dim=1)
    config = {'rank': rank, 'alpha': rank, 'targets': ['q_proj', 'v_proj']}
    save_adapter(args.output, config, merged, args.model_dir)
    if args.finetune_epochs:
        with args.calibration.open(encoding='utf-8') as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        receipt = train_sft(rows, args.output, args.model_dir,
                            epochs=args.finetune_epochs, rank=rank, alpha=rank,
                            seed=1729, init_adapter=args.output)
        print(json.dumps(receipt, sort_keys=True, allow_nan=False))
    else:
        print(json.dumps({'output': str(args.output), 'rank': rank, 'continued_training': False}))


if __name__ == '__main__':
    main()
