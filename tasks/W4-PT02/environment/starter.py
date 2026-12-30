"""Write an honest uniform-document baseline; never trains during import."""
import argparse
import json
from pathlib import Path

from frozen.data import Dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-root', default='/workspace/data/train')
    parser.add_argument('--output', default='/submission/plan.json')
    args = parser.parse_args()
    dataset = Dataset(args.train_root)
    try:
        value = {'schema_version': 1, 'weights': [1.0] * len(dataset.rows)}
    finally:
        dataset.close()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, allow_nan=False, separators=(',', ':'))
        stream.write('\n')


if __name__ == '__main__':
    main()
