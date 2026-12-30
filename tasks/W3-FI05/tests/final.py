"""Trusted private final entrypoint for Harbor 0.23.0, one-step evaluation.

Never install this file or /tests/private in the agent image. REQ-03 through
REQ-07. Candidate code is never imported by this parent.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

sys.path.insert(0, '/task/public')
import evaluate


def _final_assets():
    train, dev, names, identities = evaluate._load_public()
    final, private_identity = evaluate._load_npz('/tests/private/final.npz', 'final')
    # The private identity is not included in public/final feedback. Actual
    # private bytes are read only by the trusted parent; no private file is
    # copied into the worker root. Retain their identity in an author-only
    # evidence file outside the result/reward channel.
    private_evidence = Path('/logs/verifier/private-evidence.json')
    private_evidence.write_text(json.dumps({'final': private_identity}, allow_nan=False) + '\n', encoding='utf-8')
    private_evidence.chmod(0o600)
    fit = evaluate._join([train, dev])
    return fit, final, names, identities, range(42, 70)


def _write_json(path, value):
    temporary = path.with_name(path.name + '.trusted-tmp')
    with temporary.open('w', encoding='utf-8') as f:
        json.dump(value, f, allow_nan=False, sort_keys=True)
        f.write('\n')
    temporary.replace(path)


def main():
    logs = Path('/logs/verifier')
    logs.mkdir(parents=True, exist_ok=True)
    # Remove stale numeric rewards before starting. Infrastructure failures,
    # cancellation, malformed outputs and deadlines never receive fake zeros.
    for name in ('reward.json', 'reward.txt', 'private-evidence.json'):
        (logs / name).unlink(missing_ok=True)
    result = evaluate._run('/submission', 'final', _final_assets)
    _write_json(logs / 'result.json', result)
    score = result['score']
    if result['validity'] == 'valid' and isinstance(score, (float, int)) and math.isfinite(score):
        _write_json(logs / 'reward.json', {'reward': score})
        (logs / 'reward.txt').write_text(format(score, '.17g') + '\n', encoding='utf-8')
        return 0
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
