"""R4/R7 final adapter. This file and final data exist only in the verifier image."""
import argparse
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from develop import run, write_json

FINAL_SHA256 = 'd728cff9a3a3624cea0b01a6b3e5118d3b3482e24f7c25724b14c1cb91d41781'
FINAL_BYTES = 4464933


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('submission', nargs='?', default='/submission/model.json')
    args = parser.parse_args()
    # R3/R7: fixed submission path; no artifact-provided Python, plugins or commands.
    if args.submission != '/submission/model.json':
        print('R7: grade only accepts /submission/model.json', file=sys.stderr)
        return 3
    os.umask(0o077)
    logs = Path('/logs/verifier')
    try:
        logs.mkdir(parents=True, exist_ok=True)
        os.chmod(logs, 0o700)
        reward_path = logs / 'reward.json'
        reward_path.unlink(missing_ok=True)
        (logs / 'result.json').unlink(missing_ok=True)
    except OSError:
        print('R4/R7: infrastructure_error preparing verifier output', file=sys.stderr)
        return 3
    result = run(args.submission, HERE / 'private' / 'final.jsonl.gz',
                 FINAL_SHA256, FINAL_BYTES, 2000)
    try:
        # Author/auditor artifact only: contains private per-question statistics.
        write_json(logs / 'result.json', result)
        if result['validity'] is not None:
            # Harbor numeric channel: invalid model is zero; infrastructure is not.
            write_json(reward_path, {'reward': result['reward']})
    except OSError:
        reward_path.unlink(missing_ok=True)
        print('R4/R7: infrastructure_error writing verifier output', file=sys.stderr)
        return 3
    # Do not echo private identities, selections or labels into feedback.
    summary = {k: result[k] for k in ('task_id', 'validity', 'failure_category',
                                    'native_metrics', 'reward', 'artifact_identity', 'execution')}
    summary['execution'] = {k: v for k, v in summary['execution'].items() if k != 'data_sha256'}
    print(json.dumps(summary, allow_nan=False, separators=(',', ':')))
    return 3 if result['validity'] is None else 0


if __name__ == '__main__':
    raise SystemExit(main())
