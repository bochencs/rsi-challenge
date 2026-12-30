"""Install this and its three fi02_* dependencies in /task/public for dev use."""
import argparse
import json
from pathlib import Path
import sys
from fi02_core import CandidateError, InfrastructureError, evaluate, load_synthetic, load_public_real
from fi02_dev_transport import DevFactory
from fi02_checkpoint import FI02CheckpointStore

TASK_ID = 'FI02-v2'
DATASET_ID = 'FI02'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--suite', choices=['smoke', 'dev'], required=True)
    parser.add_argument('--data-dir', type=Path, default=Path('/task/data'))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    factory = None
    ticket = None
    store = FI02CheckpointStore("/logs/agent/research-checkpoints")
    try:
        synthetic = load_synthetic(args.data_dir / 'synthetic_dev.npz', 2, 'synthetic_dev')
        real = load_public_real(args.data_dir / 'uci_control_public.csv')
        ticket = store.begin(args.candidate, kind="development", suite=args.suite)
        factory = DevFactory(ticket["snapshot_dir"])
        result = evaluate(factory, synthetic, real, args.suite)
        result['scope'] = ('public development only; no final isolation claim' if args.suite == 'dev'
                           else 'public prefix diagnostic; not the benchmark objective')
        code = 0
    except CandidateError as exc:
        result = dict(valid=False, failure_category=exc.category, requirement_ids=[exc.requirement])
        code = 1
    except (InfrastructureError, OSError, ValueError):
        result = dict(valid=None, failure_category='infrastructure_or_missing_data', requirement_ids=['REQ-02', 'REQ-07'])
        code = 2
    result.update(task_id=TASK_ID, dataset_id=DATASET_ID, suite=args.suite)
    result['execution_evidence'] = dict(
        transport='development subprocess, JSON only',
        final_isolation_qualified=False,
        timing_scope='parent monotonic startup/request/cleanup time; parent scoring excluded',
        candidate_seconds=None if factory is None else factory.elapsed)
    # Bind only the exact frozen bytes actually passed to the public evaluator.
    result.setdefault('synthetic_improvement', None)
    result['artifact_identity'] = None if ticket is None else ticket['source_identity']
    if ticket is not None:
        try:
            store.finish(ticket, result, metric_pointer='/synthetic_improvement',
                         valid_pointer='/valid', artifact_pointer='/artifact_identity/sha256')
        except (OSError, ValueError, KeyError):
            result = dict(valid=None, failure_category='checkpoint_capture_error',
                          task_id=TASK_ID, dataset_id=DATASET_ID, suite=args.suite,
                          artifact_identity=ticket['source_identity'])
            code = 2
    text = json.dumps(result, allow_nan=False, indent=2) + '\n'
    if args.output:
        args.output.write_text(text)
    print(text, end='')
    return code


if __name__ == '__main__':
    sys.exit(main())
