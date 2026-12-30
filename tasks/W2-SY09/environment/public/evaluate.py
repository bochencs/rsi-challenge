"""Public single-evaluation driver; uses only public development inputs."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sy09_transport import primitives, run, write_result
from sy09_metric import source_identity
from checkpoint_capture import CheckpointStore


class SubmissionStore(CheckpointStore):
    def identity(self, root):
        # The same regular-file ABI as final evaluation: Python, C/C++, shell,
        # build files and license notices are not restricted to .py suffixes.
        primitive, _ = primitives()
        return source_identity(primitive.file_manifest(root))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--submission', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--correctness-only', action='store_true')
    args = p.parse_args()
    output = Path(args.output)
    if output.exists():
        p.error('output already exists; select a new --output path')
    ticket = None
    source = args.submission
    if not args.correctness_only:
        checkpoints = SubmissionStore('/logs/agent/research-checkpoints', task_id='W2-SY09')
        ticket = checkpoints.begin(source, suite='dev')
        # A source/build package may legitimately contain executable scripts.
        for name in ticket['source_identity']['files']:
            mode = (Path(source) / name).stat().st_mode
            (Path(ticket['snapshot_dir']) / name).chmod(0o755 if mode & 0o111 else 0o644)
        source = ticket['snapshot_dir']
    result = run('development', source, paired=not args.correctness_only)
    if args.correctness_only:
        result['diagnostics']['unscored_reason'] = 'Correctness-only run: no baseline ratio or reward.'
    if ticket is not None:
        checkpoints.finish(ticket, result, metric_pointer='/native_score', valid_pointer='/validity',
                           artifact_pointer='/artifact_identity/sha256')
    write_result(args.output, result)
    return 0 if result['validity'] is True else 1 if result['validity'] is False else 2


if __name__ == '__main__':
    raise SystemExit(main())
