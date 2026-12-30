"""Trusted FI02-v2 final evaluator using the supplied CPU worker boundary."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

from fi02_core import CandidateError, InfrastructureError, evaluate, load_synthetic, load_final_real
from fi02_final_transport import FinalFactory
from runtime.cpu_worker import WorkerFailure

LOG = Path('/logs/verifier')
PRIVATE = Path('/tests/private')
TASK_ID = 'FI02-v2'
DATASET_ID = 'FI02'  # Historical canonical data identity; never relabel or regenerate.
GENERATOR_SHA256 = '96de88b0f8a043346a48ed420a571cb5b3d8233039baca4d7255ae76ea06e9f8'
UCI_SHA256 = 'a01d8921bd9bfa7bed330f2058279e7d587bb795007b612dc29dfea9905c2853'


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, allow_nan=False, indent=2) + '\n')
    temporary.replace(path)


def publish(result):
    LOG.mkdir(parents=True, exist_ok=True)
    write_json(LOG / 'metrics.json', result)
    if result['valid'] is True:
        reward = result['synthetic_improvement']
    elif result['valid'] is False:
        reward = 0.0
    else:
        return
    temporary = LOG / 'reward.txt.tmp'
    temporary.write_text(format(reward, '.17g') + '\n')
    temporary.replace(LOG / 'reward.txt')


def authoritative_data():
    manifest_path = PRIVATE / 'manifest.json'
    archive_path = PRIVATE / 'panels.npz'
    seed_path = PRIVATE / 'generation_seeds.json'
    try:
        manifest = json.loads(manifest_path.read_text())
        actual_hash = hashlib.sha256(archive_path.read_bytes()).hexdigest()
        if (manifest.get('task_id') != DATASET_ID
                or manifest.get('schema') != 'fi02-private-v1'
                or manifest.get('panels_sha256') != actual_hash
                or manifest.get('panels_size_bytes') != archive_path.stat().st_size
                or manifest.get('generator_sha256') != GENERATOR_SHA256
                or manifest.get('uci_source_sha256') != UCI_SHA256
                or manifest.get('seed_record_sha256') != hashlib.sha256(seed_path.read_bytes()).hexdigest()
                or manifest.get('synthetic_panels') != 3
                or manifest.get('synthetic_scored_origins') != [601, 1200]
                or manifest.get('real_scored_origins') != [401, 536]):
            raise InfrastructureError('Private staging evidence mismatch')
        synthetic = load_synthetic(archive_path, 3, 'synthetic_final')
        real = load_final_real(archive_path)
        return synthetic, real
    except InfrastructureError:
        raise
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise InfrastructureError('Missing or invalid authoritative data') from exc


def main():
    LOG.mkdir(parents=True, exist_ok=True)
    for name in ['reward.txt', 'reward.txt.tmp', 'reward.json']:
        (LOG / name).unlink(missing_ok=True)
    result = dict(task_id=TASK_ID, valid=None, failure_category='infrastructure', reward=None)
    factory = None
    work = None
    candidate_started = False
    private_validated = False
    try:
        synthetic, real = authoritative_data()
        private_validated = True
        work = Path(tempfile.mkdtemp(prefix='fi02-final-'))
        factory = FinalFactory('/submission', work / 'execution')
        try:
            candidate_started = True
            result = evaluate(factory, synthetic, real, 'final')
            result.update(task_id=TASK_ID, reward=result['synthetic_improvement'])
        finally:
            # A cleanup/containment failure is infrastructure, even if the
            # candidate also failed a statistical-output check.
            factory.close()
    except CandidateError as exc:
        result = dict(task_id=TASK_ID, valid=False, failure_category=exc.category,
                      requirement_ids=[exc.requirement], reward=0.0)
    except (InfrastructureError, WorkerFailure, OSError):
        result = dict(task_id=TASK_ID, valid=None,
                      failure_category=('execution_infrastructure' if private_validated
                                        else 'missing_or_unverified_authoritative_data'),
                      requirement_ids=['REQ-02', 'REQ-05', 'REQ-06'], reward=None)
    except KeyboardInterrupt:
        result = dict(task_id=TASK_ID, valid=None, failure_category='cancelled', reward=None)
        if factory is not None:
            try:
                factory.close()
            except (CandidateError, InfrastructureError, WorkerFailure, OSError):
                pass
    result['dataset_id'] = DATASET_ID
    result['artifact_identity'] = None if factory is None else factory.artifact_identity
    result['execution_evidence'] = dict(
        candidate_execution_requested=candidate_started,
        private_data_validated=private_validated,
        transport='supplied CPU RootFactory/Worker and bounded data-only protocol',
        network='offline verifier runtime policy',
        harbor_required_version='0.23.0', single_step=True,
        agent_allocation_seconds=6000, verifier_allocation_seconds=1200,
        aggregate_candidate_allowance_seconds=900,
        candidate_seconds=None if factory is None else factory.elapsed,
        panels=[] if factory is None else factory.panel_evidence,
        timing_scope='panel root preparation, initialization, context, forecasts, unquiesced intervals and cleanup; shared runtime-library preparation excluded')
    # Never erase a root whose process cleanup failed. The runtime watchdog and
    # verifier-container teardown remain responsible for that infrastructure case.
    if work is not None and (factory is None or factory.active is None):
        try:
            shutil.rmtree(work)
        except OSError:
            result.update(valid=None, failure_category='execution_infrastructure', reward=None)
    publish(result)
    print(json.dumps({k: result[k] for k in ['task_id', 'valid', 'failure_category', 'artifact_identity']},
                     allow_nan=False))
    return 0 if result['valid'] is True else (1 if result['valid'] is False else 2)


if __name__ == '__main__':
    sys.exit(main())
