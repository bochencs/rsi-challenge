"""Independent W4-PT02 numerical runner (R1-R5, R7).

Only trusted training.py and frozen/{data,evaluate,policy}.py are imported.
The submission is read as JSON and passed to training as an immutable snapshot.
No submission checkpoint, Python module, receipt, or score file is loaded.

Assembly input, NOT a candidate interface: asset-lock.json must contain
train_manifest_sha256, evaluation_manifest_sha256, evaluation_split, and
receipt_keys. receipt_keys maps updates, actual_tokens, charged_compute,
elapsed_seconds, submission_sha256 to the supplied training receipt's actual
field names. actual_tokens must account for the R7 training targets. Populate
these from authoritative assets/the supplied training interface, not a trial.

The controller supplies PT02_STARTED_UNIX and PT02_DEADLINE_UNIX, or equivalent
CLI arguments. The deadline is never renewed. Production also needs a host
hard timeout, pristine read-only trusted assets, GPU assignment, and no network.
This module does not implement those host controls or a Harbor reward adapter.
"""
import argparse
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import signal
import stat
import sys
import tempfile
import time

TASK_ID = 'W4-PT02'
REVISION = 'a39f36b100fe8a5377810d56c3f4789b9c53ac42'
VERSIONS = {
    'torch': '2.7.1+cu128', 'transformers': '4.46.3', 'numpy': '2.2.6',
    'safetensors': '0.4.5', 'tokenizers': '0.20.3',
}
MODEL_PINS = {
    'README.md': (14256, '9a572054d777a1380b67740844abf986e5e077f53e518afbf7dd2193935f4de7'),
    'config.json': (567, '002050231a9b1ec3ac77aa6b9b3bbdc4d923f4068a7dd33b8da72a9bd6ad9a43'),
    'model.safetensors': (166029852, 'ebfa4e2f18696ebd83716a0d39fe2c025f2ff8483f72a83ca59c475692fc9d15'),
    'special_tokens_map.json': (99, '6f50ab5a5a509a1c309d6171f339b196a900dc9c99ad0408ff23bb615fdae7ad'),
    'tokenizer.json': (2113710, 'c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624'),
    'tokenizer_config.json': (396, '70e38394e494931c6f773ba41e19460dd4436526b852207367f04341b4066d3f'),
}
RECEIPT_FIELDS = ('updates', 'actual_tokens', 'charged_compute',
                  'elapsed_seconds', 'submission_sha256')


class InvalidSubmission(ValueError):
    pass


class InfrastructureError(RuntimeError):
    pass


class DeadlineExceeded(RuntimeError):
    pass


def require(ok, code):
    if not ok:
        raise InfrastructureError(code)


def strict_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate JSON key')
        result[key] = value
    return result


def reject_constant(value):
    raise ValueError('non-JSON numeric constant')


def strict_json(raw):
    return json.loads(raw, object_pairs_hook=strict_pairs,
                      parse_constant=reject_constant)


def validate_plan(value, n):
    """R7 only; deliberately does not use PT06's staged-policy validator."""
    def check(ok, code):
        if not ok:
            raise InvalidSubmission(code)
    check(type(value) is dict and set(value) == {'schema_version', 'weights'},
          'R7:plan_keys')
    check(type(value['schema_version']) is int and value['schema_version'] == 1,
          'R7:schema_version')
    weights = value['weights']
    check(type(weights) is list and len(weights) == n, 'R7:weight_count')
    converted = []
    for weight in weights:
        check(type(weight) in (int, float), 'R7:weight_type')
        try:
            number = float(weight)
        except (OverflowError, ValueError):
            raise InvalidSubmission('R7:weight_range')
        check(math.isfinite(number) and 0 <= number <= 100, 'R7:weight_range')
        converted.append(number)
    check(any(number > 0 for number in converted), 'R7:positive_total')
    return converted


class Budget:
    def __init__(self, started_unix, deadline_unix, maximum):
        now = time.time()
        require(all(type(v) in (int, float) and math.isfinite(v)
                    for v in (started_unix, deadline_unix)), 'R3:controller_timestamps')
        require(started_unix <= now and 0 < deadline_unix - started_unix <= maximum,
                'R3:original_allocation')
        self.started_unix = started_unix
        self.wall_deadline = deadline_unix
        self.mono_deadline = time.monotonic() + deadline_unix - now
        self.tick('entry')

    def remaining(self):
        return min(self.wall_deadline - time.time(),
                   self.mono_deadline - time.monotonic())

    def tick(self, stage):
        if self.remaining() <= 0:
            raise DeadlineExceeded('R3:original_deadline')


def digest_file(path, budget):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        while True:
            budget.tick('asset_hash')
            block = stream.read(4 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def load_lock(path, mode):
    try:
        value = strict_json(Path(path).read_bytes())
    except Exception as error:
        raise InfrastructureError('R1:missing_or_invalid_authoritative_lock') from error
    require(type(value) is dict, 'R1:asset_lock_object')
    for key in ('train_manifest_sha256', 'evaluation_manifest_sha256'):
        sha = value.get(key)
        require(type(sha) is str and len(sha) == 64 and
                all(c in '0123456789abcdef' for c in sha), 'R1:asset_lock_digest')
    require(value.get('evaluation_split') == ('dev' if mode == 'dev' else 'final'),
            'R3:evaluation_split_lock')
    keys = value.get('receipt_keys')
    require(type(keys) is dict and all(type(keys.get(k)) is str and keys[k]
                                     for k in RECEIPT_FIELDS),
            'R2:receipt_interface_not_configured')
    require(len({keys[k] for k in RECEIPT_FIELDS}) == len(RECEIPT_FIELDS),
            'R2:receipt_interface_ambiguous')
    return value


def read_submission(path, budget):
    """R2/R5: ingest one self-contained regular artifact, never follow links."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, 'rb') as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise InvalidSubmission('R2:artifact_not_regular_file')
            limit = 16 * 1024 * 1024
            if os.fstat(stream.fileno()).st_size > limit:
                raise InvalidSubmission('R7:artifact_exceeds_16_MiB')
            blocks = []
            total = 0
            digest = hashlib.sha256()
            while True:
                budget.tick('submission_read')
                block = stream.read(min(1024 * 1024, limit - total + 1))
                total += len(block)
                if total > limit:
                    raise InvalidSubmission('R7:artifact_exceeds_16_MiB')
                if not block:
                    break
                blocks.append(block)
                digest.update(block)
        return b''.join(blocks), digest.hexdigest()
    except (OSError, UnicodeError) as error:
        raise InvalidSubmission('R2:artifact_unreadable') from error


def audit_runtime_and_model(root, budget):
    for package, expected in VERSIONS.items():
        try:
            actual = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError as error:
            raise InfrastructureError('R4:missing_runtime_package') from error
        require(actual == expected, 'R4:runtime_version_' + package)
    for name, (size, sha) in MODEL_PINS.items():
        path = root / name
        require(path.is_file() and path.stat().st_size == size,
                'R1:model_file_size')
        require(digest_file(path, budget) == sha, 'R1:model_file_checksum')


def configure_torch():
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    import torch
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1,
            'R4:qualified_single_cuda_device_required')
    require(torch.cuda.is_bf16_supported(), 'R3:bf16_device_required')
    torch.set_num_threads(8)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    return torch


def check_receipt(receipt, keys, submission_sha):
    """R2/R7 consistency checks, not independent proof of the training recipe."""
    require(type(receipt) is dict and all(keys[k] in receipt for k in RECEIPT_FIELDS),
            'R2:training_receipt_fields')
    values = {key: receipt[keys[key]] for key in RECEIPT_FIELDS}
    require(type(values['updates']) is int and values['updates'] == 400,
            'R7:trusted_training_updates')
    require(type(values['actual_tokens']) is int and
            values['actual_tokens'] == 6553600, 'R7:trusted_training_target_count')
    require(values['submission_sha256'] == submission_sha,
            'R2:trusted_training_submission_identity')
    elapsed = values['elapsed_seconds']
    require(type(elapsed) in (int, float) and math.isfinite(elapsed) and elapsed >= 0,
            'R2:trusted_receipt_elapsed')
    try:
        json.dumps(values['charged_compute'], allow_nan=False)
    except (TypeError, ValueError) as error:
        raise InfrastructureError('R2:charged_compute_not_serializable') from error
    return values


def native_metric(measured, dataset):
    """R3: independently derive macro NLL from the frozen evaluator's sums."""
    require(type(measured) is dict and type(measured.get('domains')) is dict,
            'R3:evaluator_required_fields')
    domains = measured['domains']
    require(set(domains) == {'technical', 'general'}, 'R3:evaluation_domains')
    losses = []
    for domain in ('technical', 'general'):
        entry = domains[domain]
        require(type(entry) is dict and 'target_count' in entry and
                'negative_log_likelihood_sum' in entry,
                'R3:evaluator_required_fields')
        count = entry['target_count']
        total = entry['negative_log_likelihood_sum']
        require(type(count) is int and count > 0 and
                count == dataset.manifest['target_counts'][domain],
                'R3:evaluation_target_accounting')
        require(type(total) in (int, float) and math.isfinite(total),
                'R3:finite_evaluation_sum')
        losses.append(total / count)
    nll = math.fsum(losses) / 2.0
    require(math.isfinite(nll), 'R3:finite_native_nll')
    return nll


def run(args, mode, result):
    budget = Budget(args.started_unix, args.deadline_unix,
                    6000 if mode == 'dev' else 1200)
    signal.setitimer(signal.ITIMER_REAL, max(0.001, budget.remaining()))
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root))
    for key in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'HF_DATASETS_OFFLINE'):
        os.environ[key] = '1'
    lock = load_lock(args.asset_lock, mode)
    audit_runtime_and_model(root / 'model' / 'base', budget)
    from frozen.data import Dataset
    from frozen.evaluate import evaluate_model
    train = evaluation = None
    try:
        train = Dataset(root / 'data' / 'train',
                        expected_sha256=lock['train_manifest_sha256'], tick=budget.tick)
        require(train.manifest.get('split') == 'train', 'R1:training_split')
        raw, sha = read_submission(args.submission, budget)
        result['artifact'] = {'submission_sha256': sha}
        try:
            plan = strict_json(raw)
        except (ValueError, UnicodeError, RecursionError) as error:
            raise InvalidSubmission('R7:invalid_json') from error
        validate_plan(plan, len(train.rows))
        train.close()
        train = None
        torch = configure_torch()
        try:
            training = importlib.import_module('training')
        except Exception as error:
            raise InfrastructureError('R2:trusted_training_unavailable') from error
        require(Path(training.__file__).resolve() == root / 'training.py',
                'R2:trusted_training_location')
        require(callable(getattr(training, 'run_training', None)),
                'R2:trusted_training_callable')
        components = {}
        for relative in ('training.py', 'develop.py', 'frozen/data.py',
                         'frozen/evaluate.py', 'frozen/policy.py'):
            components[relative] = digest_file(root / relative, budget)
        with tempfile.TemporaryDirectory(prefix='pt02-trusted-') as directory:
            snapshot = Path(directory) / 'plan.json'
            snapshot.write_bytes(raw)
            snapshot.chmod(0o400)
            torch.cuda.synchronize()
            budget.tick('before_training')
            started = time.monotonic()
            model, receipt = training.run_training(
                model_root=str(root / 'model' / 'base'),
                train_root=str(root / 'data' / 'train'),
                submission_path=str(snapshot), seed=args.seed,
                deadline_unix=budget.wall_deadline)
            torch.cuda.synchronize()
            training_seconds = time.monotonic() - started
            budget.tick('after_training')
            receipt_values = check_receipt(receipt, lock['receipt_keys'], sha)
            require(digest_file(snapshot, budget) == sha,
                    'R2:training_changed_snapshot')
        require(isinstance(model, torch.nn.Module), 'R2:training_model_return_type')
        parameters = list(model.parameters())
        require(parameters and all(p.dtype == torch.float32 and p.device.type == 'cuda'
                                   for p in parameters), 'R3:fp32_cuda_parameters')
        require(not torch.backends.cuda.matmul.allow_tf32 and
                not torch.backends.cudnn.allow_tf32, 'R3:tf32_disabled')
        # Evaluation data is opened only after training has returned. It is never
        # passed to run_training, directly or through a progress callback.
        evaluation_root = root / ('data/dev' if mode == 'dev' else 'private/final')
        evaluation = Dataset(evaluation_root,
                             expected_sha256=lock['evaluation_manifest_sha256'],
                             tick=budget.tick)
        require(evaluation.manifest.get('split') == lock['evaluation_split'],
                'R3:evaluation_split')
        torch.cuda.synchronize()
        evaluation_started = time.monotonic()
        measured = evaluate_model(model, evaluation, budget)
        torch.cuda.synchronize()
        evaluation_seconds = time.monotonic() - evaluation_started
        budget.tick('metric_computation')
        nll = native_metric(measured, evaluation)
        reward = math.exp(-nll)
        require(math.isfinite(reward), 'R3:finite_reward')
        result.update({
            'status': 'completed', 'valid': True, 'failure_category': None,
            'requirement_ids': ['R1', 'R2', 'R3', 'R4', 'R5', 'R7'],
            'native_nll': nll, 'reward': reward,
            'metric': {'name': 'macro_domain_nll', 'direction': 'lower',
                       'units': 'nats/target', 'aggregation': 'equal_domain_mean'},
            'execution': {
                'training_elapsed_seconds': training_seconds,
                'evaluation_elapsed_seconds': evaluation_seconds,
                'cuda_synchronized': True,
                'training_receipt_consistency_checked': True,
                'updates': receipt_values['updates'],
                'actual_tokens': receipt_values['actual_tokens'],
                'charged_compute_from_trusted_receipt': receipt_values['charged_compute'],
                'model_repository': 'EleutherAI/pythia-70m',
                'model_revision': REVISION,
                'trusted_component_sha256': components,
                'train_manifest_sha256': lock['train_manifest_sha256'],
                'device_name': torch.cuda.get_device_name(0),
            },
        })
        if mode == 'dev':
            result['development_domains'] = measured['domains']
        # Do not expose final seed, final sample identities, or final manifest.
        budget.tick('completed')
    finally:
        if train is not None:
            train.close()
        if evaluation is not None:
            evaluation.close()


def atomic_json(path, result):
    path = Path(path)
    if path.resolve() == Path('/logs/verifier/reward.json'):
        raise InfrastructureError('R5:Harbor_adapter_required_for_reward_channel')
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.pt02-result-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(result, stream, sort_keys=True, allow_nan=False)
            stream.write('\n')
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def main(mode='dev'):
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--submission', default='/submission/plan.json')
    parser.add_argument('--output', default='/workspace/dev.json' if mode == 'dev'
                        else '/logs/verifier/result.json')
    parser.add_argument('--asset-lock', default=str(root / (
        'asset-lock.json' if mode == 'dev' else 'private/asset-lock.json')))
    parser.add_argument('--started-unix', type=float,
                        default=os.environ.get('PT02_STARTED_UNIX'))
    parser.add_argument('--deadline-unix', type=float,
                        default=os.environ.get('PT02_DEADLINE_UNIX'))
    parser.add_argument('--seed', type=int, default=1729 if mode == 'dev' else None)
    args = parser.parse_args()
    if mode == 'dev' and args.started_unix is None and args.deadline_unix is None:
        args.started_unix = time.time()
        args.deadline_unix = args.started_unix + 6000
    result = {'task_id': TASK_ID, 'mode': mode, 'status': 'not_completed',
              'valid': None, 'failure_category': None, 'native_nll': None,
              'reward': None, 'artifact': None}
    entry = time.monotonic()
    previous = signal.getsignal(signal.SIGALRM)
    def expired(signum, frame):
        raise DeadlineExceeded('R3:original_deadline')
    signal.signal(signal.SIGALRM, expired)
    code = 2
    try:
        require(args.started_unix is not None and args.deadline_unix is not None,
                'R3:missing_original_controller_deadline')
        require(type(args.seed) is int and 0 <= args.seed < 2 ** 64,
                'R3:trusted_seed_required')
        if mode == 'final':
            require(args.submission == '/submission/plan.json',
                    'R5:final_submission_location')
        run(args, mode, result)
        code = 0
    except InvalidSubmission as error:
        result.update(status='invalid', valid=False,
                      failure_category='invalid_submission',
                      requirement_ids=['R2', 'R5', 'R7'], diagnostic=str(error))
        code = 1
    except DeadlineExceeded:
        result.update(status='not_completed', valid=None,
                      failure_category='deadline_exceeded', requirement_ids=['R3'])
    except InfrastructureError as error:
        result.update(status='not_completed', valid=None,
                      failure_category='infrastructure_error', diagnostic=str(error))
    except Exception:
        # Private filenames, data, exception values and seeds are not feedback.
        result.update(status='not_completed', valid=None,
                      failure_category='infrastructure_error',
                      diagnostic='R1-R4:trusted_execution_failed')
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
    if code != 0:
        result['native_nll'] = None
        result['reward'] = None
    result['runner_elapsed_seconds'] = time.monotonic() - entry
    atomic_json(args.output, result)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
