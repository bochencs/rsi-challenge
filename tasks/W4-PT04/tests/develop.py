#!/usr/bin/env python3
"""Trusted development evaluator. Requirements R1-R5, R7-R9.

This file executes trusted training.py, never submitted Python or checkpoints.
Static DSL checks are deliberately conservative about node liveness (R8).
"""
import time
_ENTRY_WALL = time.time()
_ENTRY_MONO = time.monotonic()
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import signal
import stat
import sys
import tempfile

TASK_ID = 'W4-PT04'
TOP = {'schema_version', 'lr', 'weight_decay', 'states', 'nodes', 'state_updates', 'update'}
ARITY = {'add': 2, 'sub': 2, 'mul': 2, 'div': 2, 'sqrt': 1, 'abs': 1,
         'sign': 1, 'neg': 1, 'square': 1, 'mean_row': 1, 'mean_col': 1,
         'mean_all': 1, 'maximum': 2, 'minimum': 2, 'clip': 3, 'rmsnorm': 1}
VERSIONS = {'torch': '2.7.1+cu128', 'transformers': '4.46.3', 'numpy': '2.2.6',
            'safetensors': '0.4.5', 'tokenizers': '0.20.3'}
MODEL_PINS = {
 'README.md': '9a572054d777a1380b67740844abf986e5e077f53e518afbf7dd2193935f4de7',
 'config.json': '002050231a9b1ec3ac77aa6b9b3bbdc4d923f4068a7dd33b8da72a9bd6ad9a43',
 'model.safetensors': 'ebfa4e2f18696ebd83716a0d39fe2c025f2ff8483f72a83ca59c475692fc9d15',
 'special_tokens_map.json': '6f50ab5a5a509a1c309d6171f339b196a900dc9c99ad0408ff23bb615fdae7ad',
 'tokenizer.json': 'c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624',
 'tokenizer_config.json': '70e38394e494931c6f773ba41e19460dd4436526b852207367f04341b4066d3f'}

class Invalid(ValueError):
    pass

class Blocked(RuntimeError):
    pass

class Expired(TimeoutError):
    pass


def require(ok, requirement, message):
    if not ok:
        raise Invalid(requirement + ': ' + message)


def pairs(items):
    out = {}
    for key, value in items:
        require(key not in out, 'R7', 'duplicate JSON key')
        out[key] = value
    return out


def constant(value):
    raise Invalid('R7: non-JSON numeric constant')


def decode(raw):
    try:
        return json.loads(raw.decode('utf-8'), object_pairs_hook=pairs, parse_constant=constant)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise Invalid('R7: malformed JSON') from exc


def finite_number(x, lo, hi):
    try:
        return type(x) in (int, float) and math.isfinite(x) and lo <= x <= hi
    except (OverflowError, ValueError):
        return False


def broadcast(a, b):
    require(all(x == y or x == 1 or y == 1 for x, y in zip(a, b)), 'R8', 'broadcast mismatch')
    return tuple(max(x, y) for x, y in zip(a, b))


def validate_plan(plan, parameter_shapes):
    """Independent shape/budget validation, not a training implementation (R7-R8)."""
    require(type(plan) is dict and set(plan) == TOP, 'R7', 'exact top-level fields')
    require(type(plan['schema_version']) is int and plan['schema_version'] == 1, 'R7', 'schema version')
    require(finite_number(plan['lr'], 2e-6, 3e-4), 'R7', 'learning rate')
    require(finite_number(plan['weight_decay'], 0, .2), 'R7', 'weight decay')
    states, nodes = plan['states'], plan['nodes']
    require(type(states) is dict and len(states) <= 4, 'R7', 'state declarations')
    require(all(type(k) is str and v in ('full', 'row', 'col', 'scalar') for k, v in states.items()), 'R7', 'state type')
    require(type(nodes) is list and 1 <= len(nodes) <= 48, 'R7', 'node count')
    require(type(plan['state_updates']) is dict and set(plan['state_updates']) == set(states), 'R7', 'state update keys')
    names = set()
    for node in nodes:
        require(type(node) is dict and set(node) == {'name', 'op', 'args'}, 'R8', 'node fields')
        name, op, args = node['name'], node['op'], node['args']
        require(type(name) is str and len(name) <= 32 and name not in names, 'R8', 'node name')
        require(type(op) is str and op in ARITY, 'R8', 'operation')
        require(type(args) is list and len(args) == ARITY[op], 'R8', 'operation arity')
        names.add(name)
    # The public contract does not define shadowing precedence. Do not silently
    # introduce a candidate rejection rule for this authoring ambiguity.
    if set(states) & {'g', 'p', 't'} or names & (set(states) | {'g', 'p', 't'}):
        raise Invalid('R8: reserved names and state/node shadowing are forbidden')
    total_parameters = total_states = 0
    for original_shape in parameter_shapes:
        n = math.prod(original_shape)
        if n <= 0:
            raise Blocked('R1: unexpected empty base parameter')
        rows = original_shape[0] if len(original_shape) > 1 else 1
        full = (rows, n // rows)
        forms = {'full': full, 'row': (rows, 1), 'col': (1, full[1]), 'scalar': (1, 1)}
        env = {'g': full, 'p': full, 't': (1, 1)}
        env.update({k: forms[v] for k, v in states.items()})
        total_parameters += n
        total_states += sum(math.prod(forms[v]) for v in states.values())

        def ref(value):
            if type(value) is str:
                require(value in env, 'R8', 'unknown or forward reference')
                return env[value]
            require(finite_number(value, -1e6, 1e6), 'R8', 'numeric constant')
            return (1, 1)

        allocated = 0
        for node in nodes:
            shapes = [ref(arg) for arg in node['args']]
            op = node['op']
            shape = shapes[0]
            if op == 'mean_row':
                shape = (shape[0], 1)
            elif op == 'mean_col':
                shape = (1, shape[1])
            elif op == 'mean_all':
                shape = (1, 1)
            else:
                for other in shapes[1:]:
                    shape = broadcast(shape, other)
            require(shape in forms.values(), 'R8', 'node result shape')
            allocated += math.prod(shape)
            env[node['name']] = shape
        require(allocated <= 8 * max(n, 1) + 48, 'R8', 'conservative all-node allocation budget')
        for name, value in plan['state_updates'].items():
            target = forms[states[name]]
            require(broadcast(ref(value), target) == target, 'R8', 'state update cannot collapse')
        require(broadcast(ref(plan['update']), full) == full, 'R8', 'parameter update shape')
    require(total_states * 10 <= total_parameters * 11, 'R7', 'persistent state budget')
    return {'parameter_elements': total_parameters, 'persistent_state_elements': total_states,
            'persistent_state_bytes': 4 * total_states,
            'state_element_ratio': total_states / total_parameters,
            'proxy_state_element_limit': 1.10 * total_parameters,
            'node_budget_method': 'sum_all_nodes_no_liveness_credit'}


def sha(path, budget=None):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
            if budget:
                budget.tick('hash')
    return h.hexdigest()


class Budget:
    def __init__(self, seconds):
        self.deadline_unix = _ENTRY_WALL + seconds
        self.deadline_mono = _ENTRY_MONO + seconds

    def tick(self, stage, **unused):
        if time.time() >= self.deadline_unix or time.monotonic() >= self.deadline_mono:
            raise Expired('R3: original deadline')


def alarm(signum, frame):
    raise Expired('R3: original deadline')


def write_result(path, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.result-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(result, stream, allow_nan=False, sort_keys=True)
            stream.write('\n')
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def execute(args, final, result, budget):
    os.environ.update({'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                       'HF_DATASETS_OFFLINE': '1', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8',
                       'TOKENIZERS_PARALLELISM': 'false'})
    for package, version in VERSIONS.items():
        if importlib.metadata.version(package) != version:
            raise Blocked('R4: pinned scientific runtime unavailable')
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM
    from frozen.data import Dataset
    from frozen.evaluate import evaluate_model
    import training
    budget.tick('imports')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise Blocked('R3/R4: real BF16 CUDA required')
    if torch.cuda.device_count() != 1:
        raise Blocked('R4: exactly one visible GPU required')
    torch.set_num_threads(8)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    for name, expected in MODEL_PINS.items():
        if sha(Path(args.model_root) / name, budget) != expected:
            raise Blocked('R1: pinned base asset mismatch')
    config = AutoConfig.from_pretrained(args.model_root, local_files_only=True, trust_remote_code=False)
    with torch.device('meta'):
        skeleton = AutoModelForCausalLM.from_config(config, trust_remote_code=False, attn_implementation='eager')
    shapes = [tuple(p.shape) for p in skeleton.parameters()]
    del skeleton
    fd = os.open(args.submission, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, 'rb') as stream:
        require(stat.S_ISREG(os.fstat(stream.fileno()).st_mode), 'R2', 'regular JSON artifact required')
        raw = stream.read()
    digest = hashlib.sha256(raw).hexdigest()
    result['artifact'] = {'sha256': digest, 'kind': 'optimizer_program_json'}
    plan = decode(raw)
    metrics = validate_plan(plan, shapes)
    result['metrics'] = metrics
    seed = 1729
    if final:
        # This is trusted controller input, never copied into result artifacts.
        with open(args.seed_file, encoding='utf-8') as stream:
            supplied_seed = json.load(stream)
        seed = supplied_seed.get('seed') if type(supplied_seed) is dict else supplied_seed
        if type(seed) is not int or not 0 <= seed < 2 ** 64:
            raise Blocked('R3: controller seed format')
    train = evaluation = None
    try:
        train = Dataset(args.train_root, tick=budget.tick)
        evaluation = Dataset(args.eval_root, tick=budget.tick)
        if len(train.rows) != 21777 or train.manifest.get('split') != 'train':
            raise Blocked('R1: authoritative training corpus required')
        if evaluation.manifest.get('split') == 'train':
            raise Blocked('R1: evaluation cannot be training split')
        for key in ('rules_sha256', 'source_lock_sha256', 'tokenizer_sha256'):
            if train.manifest.get(key) != evaluation.manifest.get(key):
                raise Blocked('R1: corpus construction mismatch')
        if {r['group_id'] for r in train.rows} & {r['group_id'] for r in evaluation.rows}:
            raise Blocked('R1: train/evaluation component overlap')
        train.close()
        train = None
        trusted_files = [Path(training.__file__), Path(__file__)]
        trusted_files += sorted((Path(__file__).parent / 'frozen').glob('*.py'))
        result['execution']['trusted_code_sha256'] = {p.name: sha(p, budget) for p in trusted_files}
        result['execution']['device'] = torch.cuda.get_device_name(0)
        result['execution']['torch_cuda'] = torch.version.cuda
        with tempfile.TemporaryDirectory(prefix='pt04-plan-') as directory:
            snapshot = Path(directory) / 'plan.json'
            snapshot.write_bytes(raw)
            snapshot.chmod(0o400)
            torch.cuda.synchronize()
            started = time.monotonic()
            budget.tick('before_training')
            try:
                model, receipt = training.run_training(model_root=args.model_root,
                    train_root=args.train_root, submission_path=str(snapshot), seed=seed,
                    deadline_unix=budget.deadline_unix)
            except training.NonfiniteProgram as exc:
                raise Invalid('R8: nonfinite optimizer program') from exc
            torch.cuda.synchronize()
            result['execution']['training_call_seconds'] = time.monotonic() - started
            budget.tick('after_training')
            # These are checks of a trusted callable's interface, not candidate claims.
            required = {'updates', 'actual_tokens', 'charged_compute', 'elapsed_seconds', 'submission_sha256'}
            if type(receipt) is not dict or not required <= set(receipt):
                raise Blocked('R2: trusted receipt schema must be confirmed')
            if receipt['updates'] != 400 or receipt['actual_tokens'] != 6553600 or receipt['submission_sha256'] != digest:
                raise Blocked('R2/R8: trusted training accounting mismatch')
            if not finite_number(receipt['elapsed_seconds'], 0, args.seconds):
                raise Blocked('R2: trusted training elapsed time')
            parameters = list(model.parameters())
            if [tuple(p.shape) for p in parameters] != shapes:
                raise Blocked('R1/R3: returned model parameter structure')
            if not all(p.dtype == torch.float32 and p.device.type == 'cuda' for p in parameters):
                raise Blocked('R3: returned model precision/device')
            if not all(bool(torch.isfinite(p).all().item()) for p in parameters):
                raise Invalid('R8: nonfinite trained parameters')
            # No training helper, receipt, or candidate score supplies this metric.
            measured = evaluate_model(model, evaluation, budget, device='cuda')
            torch.cuda.synchronize()
            budget.tick('evaluation_complete')
            nll = measured['aggregate_nll']
            if not math.isfinite(nll):
                raise Invalid('R3: nonfinite evaluated NLL')
            result['native_nll'] = nll
            result['reward'] = math.exp(-nll)
            result['metrics'].update({'updates': 400, 'actual_tokens': 6553600,
                'charged_compute': receipt['charged_compute'],
                'evaluation_seconds': measured['elapsed_seconds']})
            if not final:
                result['metrics']['domain_nll'] = {k: v['nll'] for k, v in measured['domains'].items()}
            # Reject an unserializable trusted receipt rather than manufacture metrics.
            json.dumps(result, allow_nan=False)
            result['validity'] = True
            result['failure_category'] = None
    finally:
        if train is not None:
            train.close()
        if evaluation is not None:
            evaluation.close()


def main(final=False):
    root = Path('/tests' if final else '/workspace')
    parser = argparse.ArgumentParser()
    parser.add_argument('--submission', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--model-root', default=str(root / 'model/base'))
    parser.add_argument('--train-root', default=str(root / 'data/train'))
    parser.add_argument('--eval-root', default=str(root / ('private/final' if final else 'data/dev')))
    parser.add_argument('--seconds', type=float, default=1200 if final else 6000)
    if final:
        parser.add_argument('--seed-file', required=True)
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or not 0 < args.seconds <= (1200 if final else 6000) or (final and args.seconds != 1200):
        parser.error('R3/R4: dev allocation must be <=6000; final allocation must be 1200')
    budget = Budget(args.seconds)
    result = {'task_id': TASK_ID, 'validity': None, 'failure_category': None,
              'artifact': None, 'native_nll': None, 'reward': None, 'metrics': {},
              'execution': {'mode': 'final' if final else 'dev', 'allocation_seconds': args.seconds,
                            'deadline_policy': 'original_absolute_no_retry', 'status': 'started'}}
    signal.signal(signal.SIGALRM, alarm)
    signal.setitimer(signal.ITIMER_REAL, max(.000001, budget.deadline_mono - time.monotonic()))
    code = 3
    try:
        execute(args, final, result, budget)
        code = 0
    except Invalid as exc:
        result.update(validity=False, failure_category='invalid_submission', native_nll=None, reward=0.0)
        result['execution']['requirement_failure'] = str(exc)
        code = 2
    except Expired:
        result.update(validity=None, failure_category='deadline_exceeded', native_nll=None, reward=None)
    except Blocked as exc:
        result.update(validity=None, failure_category='authoring_or_infrastructure_blocker', native_nll=None, reward=None)
        result['execution']['requirement_failure'] = str(exc)
    except Exception as exc:
        # No exception message: it can contain private paths, documents or seeds.
        result.update(validity=None, failure_category='trusted_execution_error', native_nll=None, reward=None)
        result['execution']['exception_type'] = type(exc).__name__
    result['execution']['status'] = 'completed' if code == 0 else 'failed'
    result['execution']['elapsed_seconds'] = time.monotonic() - _ENTRY_MONO
    try:
        write_result(args.output, result)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    return code


if __name__ == '__main__':
    sys.exit(main())
