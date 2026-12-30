"""Write the fixed, label-free lexical baseline; no data access is required."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    linear = [0.0] * 32
    # Ordered exactly as the supplied features.NAMES. Fixed, not label-fitted.
    linear[0] = 3.0       # query_coverage
    linear[3] = 1.5       # title_query_coverage
    linear[9] = 0.15      # first_sentence
    linear[29] = 0.75     # uncovered_query_fraction
    model = {
        'schema_version': 1,
        'base_score': 0.0,
        'linear': linear,
        'trees': [],
        'stop_score': 0.65,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(model, allow_nan=False, separators=(',', ':')) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
