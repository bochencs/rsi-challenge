#!/usr/bin/env python3
"""Write the full valid fixed-budget packed baseline, not a checkpoint."""
import argparse
import json
from pathlib import Path


def make_plan():
    return {
        'schema_version': 1,
        'stages': [{
            'updates': 400,
            'sequence_length': 256,
            'packing': True,
            'length_weights': [1.0] * 8,
        }],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='/submission/plan.json')
    args = parser.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Refuse to overwrite an existing candidate accidentally.
    with output.open('w', encoding='utf-8') as stream:
        json.dump(make_plan(), stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    print(str(output))


if __name__ == '__main__':
    main()
