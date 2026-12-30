"""Public single-evaluation driver; uses only public development inputs."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sy09_transport import run, write_result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--submission', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--correctness-only', action='store_true')
    args = p.parse_args()
    result = run('development', args.submission, paired=not args.correctness_only)
    if args.correctness_only:
        result['diagnostics']['unscored_reason'] = 'Correctness-only run: no baseline ratio or reward.'
    write_result(args.output, result)
    return 0 if result['validity'] is True else 1 if result['validity'] is False else 2


if __name__ == '__main__':
    raise SystemExit(main())
