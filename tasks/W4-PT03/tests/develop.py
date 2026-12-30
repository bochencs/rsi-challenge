#!/usr/bin/env python3
"""R1-R5,R7-R9: trusted data-only trial driver; also used verbatim as grade.py."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import signal
import sys
import tempfile
import time

BOOT_WALL = time.time()
BOOT_MONO = time.monotonic()
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
FINAL = Path(__file__).name == 'grade.py'
CAP = 4194304000
TOKEN_CAP = 13107200
VERSIONS = {'torch': '2.7.1+cu128', 'transformers': '4.46.3', 'numpy': '2.2.6', 'safetensors': '0.4.5', 'tokenizers': '0.20.3'}
PINS = {
    'README.md': (14256, '9a572054d777a1380b67740844abf986e5e077f53e518afbf7dd2193935f4de7'),
    'config.json': (567, '002050231a9b1ec3ac77aa6b9b3bbdc4d923f4068a7dd33b8da72a9bd6ad9a43'),
    'model.safetensors': (166029852, 'ebfa4e2f18696ebd83716a0d39fe2c025f2ff8483f72a83ca59c475692fc9d15'),
    'special_tokens_map.json': (99, '6f50ab5a5a509a1c309d6171f339b196a900dc9c99ad0408ff23bb615fdae7ad'),
    'tokenizer.json': (2113710, 'c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624'),
    'tokenizer_config.json': (396, '70e38394e494931c6f773ba41e19460dd4436526b852207367f04341b4066d3f')
}


class InvalidPlan(ValueError):
    pass


def need(condition, requirement):
    if not condition:
        raise InvalidPlan(requirement)


def pairs(items):
    result = {}
    for key, value in items:
        need(key not in result, 'R7: duplicate JSON key')
        result[key] = value
    return result


def bad_constant(value):
    raise InvalidPlan('R7: nonfinite JSON constant')


def decode(data):
    return json.loads(data, object_pairs_hook=pairs, parse_constant=bad_constant)


def validate_plan(plan, counts=None):
    """R7-R8 only. Does not call the incompatible legacy frozen policy validator."""
    need(type(plan) is dict and set(plan) == {'schema_version', 'stages'}, 'R7: top-level keys')
    need(type(plan['schema_version']) is int and plan['schema_version'] == 1, 'R7: schema version')
    stages = plan['stages']
    need(type(stages) is list and 1 <= len(stages) <= 12, 'R7: stage count')
    updates = charge = predictions = 0
    for stage in stages:
        need(type(stage) is dict and set(stage) == {'updates', 'sequence_length', 'packing', 'length_weights'}, 'R7: stage keys')
        n, length = stage['updates'], stage['sequence_length']
        need(type(n) is int and n > 0, 'R7: positive integer updates')
        need(type(length) is int and length in (64, 128, 256, 512), 'R7: sequence length')
        need(type(stage['packing']) is bool, 'R7: packing boolean')
        weights = stage['length_weights']
        need(type(weights) is list and len(weights) == 8, 'R7: eight length weights')
        for weight in weights:
            need(type(weight) in (int, float), 'R7: numeric weight')
            need(0 <= weight <= 100 and math.isfinite(weight), 'R7: finite bounded weight')
        need(any(w > 0 for w in weights), 'R7: positive mass')
        if counts is not None:
            need(any(w > 0 and c > 0 for w, c in zip(weights, counts)), 'R7: nonempty eligible bucket')
        updates += n
        charge += n * 64 * length * (384 + length)
        predictions += n * 64 * length
    need(1 <= updates <= 800, 'R7: total updates')
    need(charge <= CAP, 'R8: charged compute cap')
    need(predictions <= TOKEN_CAP, 'R8: prediction bound')
    return {'updates': updates, 'charged_compute': charge, 'maximum_actual_tokens': predictions}


def bucket_counts(rows):
    edges = (64, 128, 256, 512, 1024, 2048, 4096)
    counts = [0] * 8
    for row in rows:
        n = row['usable_target_count']
        counts[sum(n >= edge for edge in edges)] += 1
    return counts


class Budget:
    def __init__(self, seconds):
        self.deadline_unix = BOOT_WALL + seconds
        self.deadline_mono = BOOT_MONO + seconds

    def tick(self, stage):
        if time.time() >= self.deadline_unix or time.monotonic() >= self.deadline_mono:
            raise TimeoutError('R3: original absolute deadline')


def alarm_handler(signum, frame):
    raise TimeoutError('R3: original absolute deadline')


def digest(path, budget=None):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        while True:
            block = stream.read(4 * 1024 * 1024)
            if not block:
                break
            h.update(block)
            if budget is not None:
                budget.tick('R1: asset audit')
    return h.hexdigest()


def audit_runtime(budget):
    # R4 allows distro Python 3.10; the old recipe's Python 3.12 pin is not used.
    for name, version in VERSIONS.items():
        if importlib.metadata.version(name) != version:
            raise RuntimeError('R4: scientific package version')
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('R3,R4: real CUDA BF16 required')
    torch.set_num_threads(8)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.cuda.synchronize()
    budget.tick('R4: runtime audit')
    return torch


def verify_model_files(root, budget):
    for name, (size, expected) in PINS.items():
        path = Path(root) / name
        if path.stat().st_size != size or digest(path, budget) != expected:
            raise RuntimeError('R1: pinned base asset mismatch')


def seed_from_file(path):
    # R3: controller input only. Never copied into results or progress output.
    value = decode(Path(path).read_bytes())
    if type(value) is dict and set(value) == {'seed'}:
        value = value['seed']
    if type(value) is not int or not 0 <= value < 2 ** 64:
        raise RuntimeError('R3: controller seed encoding')
    return value


def check_receipt(receipt, totals, sha):
    # R2,R8: receipt is returned by trusted training, not by a submission.
    if type(receipt) is not dict:
        raise RuntimeError('R2: training receipt')
    for key in ('updates', 'actual_tokens', 'charged_compute'):
        if type(receipt.get(key)) is not int:
            raise RuntimeError('R2: training accounting type')
    if receipt['updates'] != totals['updates'] or receipt['charged_compute'] != totals['charged_compute']:
        raise RuntimeError('R2,R8: incomplete or inconsistent training')
    if not 0 < receipt['actual_tokens'] <= min(TOKEN_CAP, totals['maximum_actual_tokens']):
        raise RuntimeError('R8: actual prediction accounting')
    elapsed = receipt.get('elapsed_seconds')
    if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
        raise RuntimeError('R2: training elapsed field')
    if receipt.get('submission_sha256') != sha:
        raise RuntimeError('R2: training artifact identity')
    return {k: receipt[k] for k in ('updates', 'actual_tokens', 'charged_compute', 'elapsed_seconds', 'submission_sha256')}


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.trusted-result-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(value, stream, allow_nan=False, sort_keys=True)
            stream.write('\n')
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def execute(args):
    budget = Budget(args.seconds)
    result = {'task_id': 'W4-PT03', 'artifact': {'path': str(args.submission), 'sha256': None}, 'valid': None, 'failure_category': None, 'native_nll': None, 'reward': None, 'metrics': {}, 'execution_evidence': {}}
    phase = 'infrastructure'
    evaluation = None
    signal.signal(signal.SIGALRM, alarm_handler)
    signal.setitimer(signal.ITIMER_REAL, max(0.001, budget.deadline_mono - time.monotonic()))
    try:
        budget.tick('R3: entry')
        phase = 'submission'
        raw = Path(args.submission).read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        result['artifact']['sha256'] = sha
        plan = decode(raw)
        totals = validate_plan(plan)
        phase = 'infrastructure'
        os.environ.update({'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'HF_DATASETS_OFFLINE': '1', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8', 'TOKENIZERS_PARALLELISM': 'false'})
        sys.path.insert(0, str(HERE))
        from frozen.data import Dataset
        from frozen.evaluate import evaluate_model
        torch = audit_runtime(budget)
        verify_model_files(args.model_root, budget)
        train = Dataset(args.train_root, tick=budget.tick)
        try:
            if train.manifest.get('split') != 'train' or len(train.rows) != 21777:
                raise RuntimeError('R1: immutable full training split')
            counts = bucket_counts(train.rows)
            groups = {row['group_id'] for row in train.rows}
            train_sha = train.manifest_sha256
        finally:
            train.close()
        phase = 'submission'
        totals = validate_plan(plan, counts)
        result['valid'] = True
        phase = 'infrastructure'
        seed = seed_from_file(args.seed_file) if FINAL else 1729
        import training
        result['execution_evidence'] = {
            'trusted_training_sha256': digest(Path(training.__file__), budget),
            'evaluator_sha256': digest(HERE / 'frozen' / 'evaluate.py', budget),
            'data_reader_sha256': digest(HERE / 'frozen' / 'data.py', budget),
            'train_manifest_sha256': train_sha,
            'base_weights_sha256': PINS['model.safetensors'][1],
            'cuda_device': torch.cuda.get_device_name(),
            'cuda_runtime': torch.version.cuda,
            'package_versions': dict(VERSIONS),
            'mode': 'final' if FINAL else 'development',
            'training_execution': 'trusted_callable; submission parsed only as JSON'
        }
        with tempfile.TemporaryDirectory(prefix='trusted-plan-') as temporary:
            snapshot = Path(temporary) / 'plan.json'
            snapshot.write_bytes(raw)
            snapshot.chmod(0o400)
            torch.cuda.synchronize()
            training_started = time.monotonic()
            phase = 'training'
            model, receipt = training.run_training(model_root=str(args.model_root), train_root=str(args.train_root), submission_path=str(snapshot), seed=seed, deadline_unix=budget.deadline_unix)
            torch.cuda.synchronize()
            measured_training_seconds = time.monotonic() - training_started
        budget.tick('R2: training returned')
        receipt = check_receipt(receipt, totals, sha)
        if torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32:
            raise RuntimeError('R3: TF32 enabled')
        parameters = list(model.parameters())
        if not parameters or any(p.dtype != torch.float32 or p.device.type != 'cuda' for p in parameters):
            raise RuntimeError('R3: CUDA FP32 parameters')
        if any(not bool(torch.isfinite(p).all().item()) for p in parameters):
            raise RuntimeError('R3: nonfinite model parameters')
        result['metrics']['training'] = receipt
        result['execution_evidence']['measured_training_seconds'] = measured_training_seconds
        phase = 'infrastructure'
        # R2: evaluation data are opened only after training and never passed to it.
        evaluation = Dataset(args.eval_root, tick=budget.tick)
        expected_split = 'final' if FINAL else 'dev'
        if evaluation.manifest.get('split') != expected_split:
            raise RuntimeError('R1,R5: evaluation split identity')
        if groups.intersection(row['group_id'] for row in evaluation.rows):
            raise RuntimeError('R1: train/evaluation component overlap')
        phase = 'evaluation'
        measured = evaluate_model(model, evaluation, budget, device='cuda')
        domains = measured['domains']
        # R3: preserve the supplied macro-domain mean, not a pooled-token mean.
        nll = math.fsum(domains[d]['negative_log_likelihood_sum'] / domains[d]['target_count'] for d in ('technical', 'general')) / 2
        if not math.isfinite(nll):
            raise RuntimeError('R3: nonfinite evaluation')
        reward = math.exp(-nll)
        torch.cuda.synchronize()
        budget.tick('R3: completed')
        result['native_nll'] = nll
        result['reward'] = reward
        result['metrics']['evaluation_seconds'] = measured['elapsed_seconds']
        result['metrics']['evaluation'] = measured
        # R3,R5: no private seed, document identity, text, or per-example feedback.
        if not FINAL:
            result['metrics']['domain_nll'] = {d: domains[d]['nll'] for d in ('technical', 'general')}
    except TimeoutError:
        result.update(failure_category='deadline_exceeded', native_nll=None, reward=None)
    except (InvalidPlan, json.JSONDecodeError, UnicodeError):
        if phase == 'submission':
            result.update(valid=False, failure_category='invalid_submission', native_nll=None, reward=None)
        else:
            result.update(valid=None, failure_category='infrastructure_error', native_nll=None, reward=None)
    except Exception:
        category = {'submission': 'submission_io_error', 'training': 'trusted_training_error', 'evaluation': 'evaluation_error'}.get(phase, 'infrastructure_error')
        result.update(failure_category=category, native_nll=None, reward=None)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        if evaluation is not None:
            evaluation.close()
    result['execution_evidence']['measured_total_seconds'] = time.monotonic() - BOOT_MONO
    return result


def main():
    parser = argparse.ArgumentParser(description='R2-R5 trusted data-only evaluator')
    parser.add_argument('--submission', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model-root', type=Path, default=HERE / 'model/base')
    parser.add_argument('--train-root', type=Path, default=HERE / 'data/train')
    parser.add_argument('--eval-root', type=Path, default=HERE / ('private/final' if FINAL else 'data/dev'))
    parser.add_argument('--seconds', type=float, default=1200 if FINAL else 6000)
    parser.add_argument('--seconds1200', action='store_const', const=1200, dest='seconds')
    if FINAL:
        parser.add_argument('--seed-file', type=Path, required=True)
        parser.add_argument('--no-harbor-reward', action='store_true', help='Trusted external adapter owns reward output')
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or not 0 < args.seconds <= (1200 if FINAL else 6000):
        parser.error('R3,R4: allocation exceeds public bound')
    result = execute(args)
    atomic_json(args.output, result)
    if FINAL and not args.no_harbor_reward:
        reward_path = Path('/logs/verifier/reward.json')
        reward_path.unlink(missing_ok=True)
        if result.get('failure_category') is None and result.get('valid') is True:
            atomic_json(reward_path, {'reward': result['reward']})
        elif result.get('valid') is False and result.get('failure_category') == 'invalid_submission':
            atomic_json(reward_path, {'reward': 0.0})
        # Infrastructure, cancellation and timeout deliberately have no reward file.
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0 if result['failure_category'] is None else 2


if __name__ == '__main__':
    raise SystemExit(main())
