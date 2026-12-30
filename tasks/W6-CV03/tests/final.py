"""Trusted Harbor single-step adapter. Requirements R3-R6.

Only this parent writes reward.json. Infrastructure failures have no numeric
reward and exit nonzero; malformed submissions have validity=false and reward
zero, with no fabricated raw metric. A valid model receives its native primary
fraction, even if its improvement is negative.
"""
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, '/tests/public')
from evaluate import evaluate, sha256


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, allow_nan=False, sort_keys=True) + '\n')
    os.replace(temporary, path)


def main():
    log = Path('/logs/verifier')
    log.mkdir(parents=True, exist_ok=True)
    reward_path = log / 'reward.json'
    if reward_path.exists():
        reward_path.unlink()
    try:
        report_path = Path('/tests/private/asset_report.json')
        if report_path.is_symlink() or report_path.stat().st_uid != 0 or report_path.stat().st_mode & 0o077:
            raise RuntimeError('R3/R6: private author report permissions')
        report = json.loads(report_path.read_text())
        for logical, path in [('tests/data/fit.npz', '/tests/data/fit.npz'), ('tests/private/final.npz', '/tests/private/final.npz')]:
            if sha256(path) != report['output_sha256'][logical]:
                raise RuntimeError('R1-R3: authoritative asset checksum mismatch')
        if report.get('private_split_status') != 'upstream_official_test_with_author_shuffle':
            raise RuntimeError('R1/R3: unexpected provenance status')
        result = evaluate('/submission', '/tests/data/fit.npz', '/tests/private/final.npz', seed=913)
        result['execution_evidence']['author_report_sha256'] = sha256(report_path)
        result['execution_evidence']['privacy_limitation'] = 'Official upstream test labels are historically public; the episode withholds query associations. No contamination-free claim.'
    except Exception as exc:
        result = {'task_id': 'W6-CV03', 'valid': None, 'failure_category': 'infrastructure',
                  'failure_detail': type(exc).__name__, 'metrics': None,
                  'artifact': None, 'execution_evidence': {}, 'requirement_ids': ['R1', 'R3', 'R6']}
    atomic_json(log / 'result.json', result)
    if result['valid'] is None:
        return 3
    reward = result['metrics']['primary'] if result['valid'] else 0.0
    atomic_json(reward_path, {'reward': reward})
    # Detailed final evidence stays in verifier logs, not a label-bearing query.
    print(json.dumps({'task_id': 'W6-CV03', 'valid': result['valid'], 'failure_category': result['failure_category'], 'metrics': result['metrics']}, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
