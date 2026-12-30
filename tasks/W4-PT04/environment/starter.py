"""Write the public, valid full-state momentum JSON submission."""
import argparse
import json
from pathlib import Path


def starter_program():
    return {
        'schema_version': 1,
        'lr': 3e-5,
        'weight_decay': 0.1,
        'states': {'m': 'full'},
        'nodes': [
            {'name': 'old_m', 'op': 'mul', 'args': [0.9, 'm']},
            {'name': 'new_g', 'op': 'mul', 'args': [0.1, 'g']},
            {'name': 'next_m', 'op': 'add', 'args': ['old_m', 'new_g']},
        ],
        'state_updates': {'m': 'next_m'},
        'update': 'next_m',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='/submission/plan.json')
    args = parser.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', encoding='utf-8') as stream:
        json.dump(starter_program(), stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    print(str(output))


if __name__ == '__main__':
    main()
