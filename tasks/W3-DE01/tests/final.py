"""Single-step trusted final verifier. Never imports candidate Python.

Machine result schema is local to this draft because no caller result schema
was supplied. Validity and native quality are separate. Missing authoritative
data, runtime failures and cancellations do not produce a fabricated reward.
Private per-query results, IDs and labels are never printed.
"""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '4'

import hashlib
import json
from pathlib import Path
import sys
import time

# python -I deliberately omits script/CWD import search paths. Restore only
# this trusted, image-owned directory, never /workspace or /submission.
TRUSTED = Path(__file__).resolve().parent
sys.path.insert(0, str(TRUSTED))
from scorer import (
    TASK_ID, ArtifactError, DataError, execution_evidence, load_private,
    load_student, require_runtime, score_model,
)

RESULT = Path('/logs/verifier/result.json')
REWARD = Path('/logs/verifier/reward.json')


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8') as f:
        json.dump(value, f, allow_nan=False, sort_keys=True)
        f.write('\n')
    os.replace(temporary, path)


def main():
    start = time.perf_counter()
    artifact = None
    hashes = {}
    reward = None
    status = 2
    REWARD.parent.mkdir(parents=True, exist_ok=True)
    REWARD.unlink(missing_ok=True)
    try:
        require_runtime()
        # Validate authoritative data independently of the candidate. Missing
        # private assets must not be reported as a candidate's zero quality.
        corpora, queries, qrels, hashes = load_private(
            '/tests/assets/corpora', '/tests/private/data')
        model, artifact = load_student('/submission/student.npz')
        metrics = score_model(model, corpora, queries, qrels)
        result = {'task_id': TASK_ID, 'valid': True, 'failure_category': None,
                  'requirements': ['REQ-01', 'REQ-02', 'REQ-03', 'REQ-04', 'REQ-05', 'REQ-06', 'REQ-07'],
                  'metrics': metrics, 'artifact': artifact}
        reward = metrics['macro_ndcg_at_10']
        status = 0
    except ArtifactError as exc:
        result = {'task_id': TASK_ID, 'valid': False,
                  'failure_category': 'invalid_artifact',
                  'requirements': [exc.requirement], 'message': str(exc),
                  'metrics': None, 'artifact': exc.artifact}
        # This is invalidity, not an asserted native quality measurement.
        reward = 0.0
        status = 0
    except DataError as exc:
        result = {'task_id': TASK_ID, 'valid': None,
                  'failure_category': 'data_or_runtime_error',
                  'requirements': [exc.requirement],
                  'message': 'Authoritative data or runtime preflight failed; author intervention required.',
                  'metrics': None, 'artifact': artifact}
    except KeyboardInterrupt:
        result = {'task_id': TASK_ID, 'valid': None,
                  'failure_category': 'cancelled', 'requirements': ['REQ-07'],
                  'metrics': None, 'artifact': artifact}
        status = 130
    except Exception as exc:
        # Avoid exposing hidden records through exception strings/tracebacks.
        result = {'task_id': TASK_ID, 'valid': None,
                  'failure_category': 'infrastructure_error',
                  'requirements': ['REQ-07'], 'error_type': type(exc).__name__,
                  'metrics': None, 'artifact': artifact}
    result['execution'] = execution_evidence(start, hashes)
    result['execution']['trusted_source_sha256'] = {
        name: hashlib.sha256((TRUSTED / name).read_bytes()).hexdigest()
        for name in ('final.py', 'scorer.py', 'student_inference.py', 'develop.py')
    }
    result['execution']['execution_mode'] = 'trusted interpreter; data-only NPZ; single-step'
    atomic_json(RESULT, result)
    if reward is not None:
        # Conventional Harbor scalar adapter. Its use must be confirmed by the
        # caller because an explicit adapter/schema was not included in input.
        atomic_json(REWARD, {'reward': reward})
    # Keep reward and private data fingerprints out of verbose stdout.
    print(json.dumps({'task_id': TASK_ID, 'valid': result['valid'],
                      'failure_category': result['failure_category'],
                      'result_file': str(RESULT)}, sort_keys=True))
    return status


if __name__ == '__main__':
    raise SystemExit(main())
