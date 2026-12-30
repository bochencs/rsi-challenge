"""Trusted data-only optimizer training. No evaluation or controller dispatch.

The caller supplies immutable assets, the trusted seed and one absolute deadline.
Only JSON arithmetic programs are read from submission_path.
"""
import gc
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import time

from frozen.data import Dataset
from frozen.policy import _constant, _pairs, require, sha256_file


SCIENTIFIC_VERSIONS = {
    'torch': '2.7.1+cu128',
    'transformers': '4.46.3',
    'numpy': '2.2.6',
    'safetensors': '0.4.5',
    'tokenizers': '0.20.3',
}
MODEL_REVISION = 'a39f36b100fe8a5377810d56c3f4789b9c53ac42'
MODEL_FILES = {
    'README.md': (14256, '9a572054d777a1380b67740844abf986e5e077f53e518afbf7dd2193935f4de7'),
    'config.json': (567, '002050231a9b1ec3ac77aa6b9b3bbdc4d923f4068a7dd33b8da72a9bd6ad9a43'),
    'model.safetensors': (166029852, 'ebfa4e2f18696ebd83716a0d39fe2c025f2ff8483f72a83ca59c475692fc9d15'),
    'special_tokens_map.json': (99, '6f50ab5a5a509a1c309d6171f339b196a900dc9c99ad0408ff23bb615fdae7ad'),
    'tokenizer.json': (2113710, 'c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624'),
    'tokenizer_config.json': (396, '70e38394e494931c6f773ba41e19460dd4436526b852207367f04341b4066d3f'),
}
ARITIES = {
    'add': 2, 'sub': 2, 'mul': 2, 'div': 2,
    'sqrt': 1, 'abs': 1, 'sign': 1, 'neg': 1, 'square': 1,
    'mean_row': 1, 'mean_col': 1, 'mean_all': 1,
    'maximum': 2, 'minimum': 2, 'clip': 3, 'rmsnorm': 1,
}
STATE_KINDS = {'full', 'row', 'col', 'scalar'}
RESERVED = {'g', 'p', 't'}


class NonfiniteProgram(ValueError):
    """Candidate arithmetic produced a forbidden nonfinite value."""


class DeadlineExpired(TimeoutError):
    """The original controller allocation has expired; never a partial score."""


class Deadline:
    def __init__(self, deadline_unix):
        require(type(deadline_unix) in (int, float), 'numeric absolute deadline required')
        require(math.isfinite(deadline_unix), 'finite absolute deadline required')
        self.entry_wall = time.time()
        self.entry_mono = time.monotonic()
        remaining = deadline_unix - self.entry_wall
        require(remaining <= 6000, 'remaining allocation exceeds 6000 seconds')
        self.wall_deadline = deadline_unix
        self.mono_deadline = self.entry_mono + remaining
        self.tick('entry')

    def tick(self, stage):
        if time.time() >= self.wall_deadline or time.monotonic() >= self.mono_deadline:
            raise DeadlineExpired('original absolute deadline reached during ' + stage)

    def elapsed(self):
        return time.monotonic() - self.entry_mono


def _number(value, label, low=None, high=None):
    require(type(value) in (int, float), label + ': JSON number required')
    try:
        number = float(value)
    except (OverflowError, ValueError) as error:
        raise ValueError(label + ': number not representable') from error
    require(math.isfinite(number), label + ': finite number required')
    if low is not None:
        require(number >= low, label + ': below bound')
    if high is not None:
        require(number <= high, label + ': above bound')
    return number


def _reference(value, available):
    if type(value) is str:
        require(value in available, 'unknown or forward reference: ' + value)
        return value
    return _number(value, 'constant', -1e6, 1e6)


def parse_program(raw):
    """Validate syntax without executing or importing submitted content."""
    value = json.loads(raw.decode('utf-8'), object_pairs_hook=_pairs,
                       parse_constant=_constant)
    keys = {'schema_version', 'lr', 'weight_decay', 'states', 'nodes',
            'state_updates', 'update'}
    require(type(value) is dict and set(value) == keys, 'optimizer program keys')
    require(type(value['schema_version']) is int and value['schema_version'] == 1,
            'schema_version must be integer 1')
    lr = _number(value['lr'], 'lr', 2e-6, 3e-4)
    wd = _number(value['weight_decay'], 'weight_decay', 0, 0.2)
    states = value['states']
    require(type(states) is dict and len(states) <= 4, 'at most four state declarations')
    for name, kind in states.items():
        require(type(name) is str and name not in RESERVED, 'reserved state name')
        require(type(kind) is str and kind in STATE_KINDS, 'state shape declaration')
    nodes = value['nodes']
    require(type(nodes) is list and 1 <= len(nodes) <= 48, 'node count must be 1..48')
    available = RESERVED | set(states)
    converted = []
    for node in nodes:
        require(type(node) is dict and set(node) == {'name', 'op', 'args'}, 'node keys')
        name, op, args = node['name'], node['op'], node['args']
        require(type(name) is str and len(name) <= 32 and name not in available,
                'node name must be unique and at most 32 characters')
        require(type(op) is str and op in ARITIES, 'unknown operation')
        require(type(args) is list and len(args) == ARITIES[op], 'operation arity')
        args = [_reference(arg, available) for arg in args]
        converted.append({'name': name, 'op': op, 'args': args})
        available.add(name)
    updates = value['state_updates']
    require(type(updates) is dict and set(updates) == set(states), 'state update keys')
    updates = {name: _reference(ref, available) for name, ref in updates.items()}
    update = _reference(value['update'], available)
    return {'schema_version': 1, 'lr': lr, 'weight_decay': wd,
            'states': dict(states), 'nodes': converted,
            'state_updates': updates, 'update': update}


def _broadcast(*shapes):
    result = [1, 1]
    for shape in shapes:
        for dim in range(2):
            a, b = result[dim], shape[dim]
            require(a == b or a == 1 or b == 1, 'incompatible broadcasting')
            result[dim] = max(a, b)
    return tuple(result)


def _parameter_shape(parameter):
    n = parameter.numel()
    require(n > 0, 'empty parameter unsupported by pinned model')
    rows = parameter.shape[0] if parameter.ndim > 1 else 1
    return int(rows), int(n // rows)


def _shapes(rows, cols):
    return {'full': (rows, cols), 'row': (rows, 1),
            'col': (1, cols), 'scalar': (1, 1)}


def analyze_parameter(program, rows, cols):
    """Static broadcast analysis and conservative all-node element accounting."""
    kinds = _shapes(rows, cols)
    shapes = {'g': kinds['full'], 'p': kinds['full'], 't': kinds['scalar']}
    shapes.update({name: kinds[kind] for name, kind in program['states'].items()})

    def shape_of(ref):
        return shapes[ref] if type(ref) is str else (1, 1)

    node_elements = 0
    for node in program['nodes']:
        inputs = [shape_of(ref) for ref in node['args']]
        op = node['op']
        if op == 'mean_row':
            output = (inputs[0][0], 1)
        elif op == 'mean_col':
            output = (1, inputs[0][1])
        elif op == 'mean_all':
            output = (1, 1)
        else:
            output = _broadcast(*inputs)
        require(output in kinds.values(), 'node result is not full, row, col or scalar')
        shapes[node['name']] = output
        node_elements += output[0] * output[1]
    require(node_elements <= 8 * max(rows * cols, 1) + 48,
            'conservative all-node element budget exceeded')
    for name, ref in program['state_updates'].items():
        target = kinds[program['states'][name]]
        require(_broadcast(shape_of(ref), target) == target,
                'state update cannot broadcast to declared shape: ' + name)
    require(_broadcast(shape_of(program['update']), kinds['full']) == kinds['full'],
            'update cannot broadcast to parameter shape')
    state_elements = sum(kinds[kind][0] * kinds[kind][1]
                         for kind in program['states'].values())
    return state_elements, node_elements


def learning_rate_multiplier(update):
    require(type(update) is int and 1 <= update <= 400, 'one-based update index')
    if update <= 20:
        return update / 20.0
    return 0.1 + 0.45 * (1.0 + math.cos(math.pi * (update - 20) / 380.0))


class UniformPackedSampler:
    """Uniform document draws; a continuous content-plus-EOS stream and lookahead."""
    def __init__(self, dataset, seed, budget):
        import numpy as np
        self.np = np
        self.dataset = dataset
        self.rng = np.random.Generator(np.random.PCG64(seed))
        self.budget = budget
        self.content = None
        self.position = 0
        self.lookahead = None
        self.targets = 0
        self.updates = 0
        self.document_draws = 0

    def _read(self, count):
        np = self.np
        out = np.empty(count, dtype=np.int64)
        used = 0
        while used < count:
            self.budget.tick('sampling')
            if self.content is None:
                index = int(self.rng.integers(0, len(self.dataset.rows)))
                self.content = self.dataset.document(index)
                self.position = 0
                self.document_draws += 1
            available = len(self.content) - self.position
            if available:
                take = min(available, count - used)
                out[used:used + take] = self.content[self.position:self.position + take]
                used += take
                self.position += take
            else:
                out[used] = 0
                used += 1
                self.content = None
        return out

    def next_update(self):
        require(self.updates < 400, 'sampler update limit')
        if self.lookahead is None:
            packed = self._read(16385)
        else:
            packed = self.np.empty(16385, dtype=self.np.int64)
            packed[0] = self.lookahead
            packed[1:] = self._read(16384)
        self.lookahead = int(packed[-1])
        self.targets += 16384
        self.updates += 1
        return packed[:-1].reshape(64, 256), packed[1:].reshape(64, 256)


class OptimizerProgram:
    """An explicit arithmetic interpreter, never eval/exec or a submitted callable."""
    def __init__(self, parameters, program, budget):
        import torch
        self.torch = torch
        self.parameters = list(parameters)
        self.program = program
        self.budget = budget
        self.parameter_shapes = [_parameter_shape(p) for p in self.parameters]
        self.parameter_elements = sum(p.numel() for p in self.parameters)
        state_elements = node_elements = 0
        for rows, cols in self.parameter_shapes:
            budget.tick('program_shape_audit')
            state_count, node_count = analyze_parameter(program, rows, cols)
            state_elements += state_count
            node_elements += node_count
        require(10 * state_elements <= 11 * self.parameter_elements,
                'persistent state exceeds 1.10 model element budget')
        self.state_elements = state_elements
        self.node_elements = node_elements
        self.state_element_limit = (11 * self.parameter_elements) // 10
        # No persistent tensor is allocated until the complete shape audit succeeds.
        self.states = []
        for p, (rows, cols) in zip(self.parameters, self.parameter_shapes):
            budget.tick('state_allocation')
            kinds = _shapes(rows, cols)
            self.states.append({name: torch.zeros(kinds[kind], dtype=torch.float32,
                                                 device=p.device)
                                for name, kind in program['states'].items()})
        self.clock = torch.zeros((1, 1), dtype=torch.float32, device='cuda')
        self.constants = {}
        refs = [arg for node in program['nodes'] for arg in node['args']]
        refs += list(program['state_updates'].values()) + [program['update']]
        for ref in refs:
            if type(ref) is not str:
                key = float(ref).hex()
                if key not in self.constants:
                    self.constants[key] = torch.tensor([[float(ref)]], dtype=torch.float32,
                                                       device='cuda')
        self.completed_updates = 0

    def _get(self, ref, env):
        if type(ref) is str:
            return env[ref]
        return self.constants[float(ref).hex()]

    def _operation(self, op, args):
        torch = self.torch
        x = args[0]
        if op == 'add':
            return x + args[1]
        if op == 'sub':
            return x - args[1]
        if op == 'mul':
            return x * args[1]
        if op == 'div':
            return x / args[1]
        if op == 'sqrt':
            return torch.sqrt(x)
        if op == 'abs':
            return torch.abs(x)
        if op == 'sign':
            return torch.sign(x)
        if op == 'neg':
            return torch.neg(x)
        if op == 'square':
            return torch.square(x)
        if op == 'mean_row':
            return x.mean(dim=1, keepdim=True)
        if op == 'mean_col':
            return x.mean(dim=0, keepdim=True)
        if op == 'mean_all':
            return x.mean().reshape(1, 1)
        if op == 'maximum':
            return torch.maximum(x, args[1])
        if op == 'minimum':
            return torch.minimum(x, args[1])
        if op == 'clip':
            return torch.minimum(torch.maximum(x, args[1]), args[2])
        if op == 'rmsnorm':
            return x / torch.sqrt((x * x).mean() + 1e-16)
        raise RuntimeError('internal unvalidated operation')

    def step(self, update):
        torch = self.torch
        require(update == self.completed_updates + 1, 'optimizer step sequence')
        lr = self.program['lr'] * learning_rate_multiplier(update)
        decay = 1.0 - lr * self.program['weight_decay']
        with torch.no_grad():
            self.clock.fill_(float(update))
            finite = torch.ones((), dtype=torch.bool, device='cuda')
            for index, (p, shape) in enumerate(zip(self.parameters, self.parameter_shapes)):
                self.budget.tick('optimizer_parameter')
                require(p.grad is not None, 'pinned model parameter lacks gradient')
                old = self.states[index]
                env = {'g': p.grad.detach().reshape(shape),
                       'p': p.detach().reshape(shape), 't': self.clock}
                env.update(old)
                for node in self.program['nodes']:
                    args = [self._get(ref, env) for ref in node['args']]
                    value = self._operation(node['op'], args)
                    env[node['name']] = value
                    finite.logical_and_(torch.isfinite(value).all())
                # Snapshot before mutating p or replacing any state. This also handles
                # direct references to p/states and aliased reductions correctly.
                delta = self._get(self.program['update'], env).expand(shape).clone()
                new = {name: self._get(ref, env).expand(old[name].shape).clone()
                       for name, ref in self.program['state_updates'].items()}
                finite.logical_and_(torch.isfinite(delta).all())
                for state in new.values():
                    finite.logical_and_(torch.isfinite(state).all())
                p.mul_(decay)
                p.add_(delta.reshape_as(p), alpha=-lr)
                finite.logical_and_(torch.isfinite(p).all())
                self.states[index] = new
                # Keep all nodes live until this parameter is complete, then release.
                del env, args, value, delta, new, old
            if not bool(finite.item()):
                raise NonfiniteProgram('nonfinite optimizer node, state, update or parameter')
        self.completed_updates += 1


def _check_runtime():
    # The supplied source recipe's Python 3.12 pin is deliberately not used:
    # this task specifies Python 3.10 instead.
    for package, expected in SCIENTIFIC_VERSIONS.items():
        require(importlib.metadata.version(package) == expected,
                'scientific runtime version mismatch: ' + package)


def _verify_model(root, budget):
    root = Path(root)
    verified = {}
    for name, (size, digest) in MODEL_FILES.items():
        path = root / name
        budget.tick('model_audit')
        require(path.stat().st_size == size, 'model byte count: ' + name)
        require(sha256_file(path, budget.tick) == digest, 'model checksum: ' + name)
        verified[name] = digest
    return verified


def run_training(*, model_root, train_root, submission_path, seed, deadline_unix):
    """Fresh-base CUDA training only; return (model, measured receipt).

    No evaluation inputs, evaluation imports, scores, hidden seeds or checkpoint
    restoration are accepted. Failures propagate rather than returning fake scores.
    """
    budget = Deadline(deadline_unix)
    require(type(seed) is int and 0 <= seed < 2 ** 64, 'trusted uint64 seed required')
    raw = Path(submission_path).read_bytes()
    submission_sha256 = hashlib.sha256(raw).hexdigest()
    program = parse_program(raw)
    budget.tick('submission_validation')
    _check_runtime()
    model_files = _verify_model(model_root, budget)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    import torch
    from transformers import AutoModelForCausalLM
    torch.set_num_threads(8)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    require(torch.cuda.is_available(), 'real CUDA device required')
    require(torch.cuda.is_bf16_supported(), 'CUDA BF16 support required')
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    train = None
    try:
        train = Dataset(train_root, tick=budget.tick)
        require(train.manifest['split'] == 'train', 'training split identity')
        require(len(train.rows) == 21777, 'canonical PT06 training document count')
        budget.tick('fresh_base_load')
        model = AutoModelForCausalLM.from_pretrained(
            str(model_root), local_files_only=True, use_safetensors=True,
            trust_remote_code=False, attn_implementation='eager',
            torch_dtype=torch.float32)
        model.config.use_cache = False
        model.requires_grad_(True)
        parameters = list(model.parameters())
        require(all(p.dtype == torch.float32 for p in parameters), 'FP32 parameters required')
        # Shape and allocation limits are checked against the actual fresh model.
        # Analyze on CPU before moving the model or allocating optimizer states.
        parameter_elements = sum(p.numel() for p in parameters)
        persistent_elements = 0
        for p in parameters:
            budget.tick('preallocation_shape_audit')
            states, _ = analyze_parameter(program, *_parameter_shape(p))
            persistent_elements += states
        require(10 * persistent_elements <= 11 * parameter_elements,
                'persistent state exceeds 1.10 model element budget')
        model.to('cuda')
        require(all(p.dtype == torch.float32 and p.device.type == 'cuda'
                    for p in model.parameters()), 'CUDA FP32 model required')
        optimizer = OptimizerProgram(model.parameters(), program, budget)
        sampler = UniformPackedSampler(train, seed, budget)
        model.train()
        training_start = time.monotonic()
        updates = targets = 0
        for update in range(1, 401):
            budget.tick('training_update')
            x_np, y_np = sampler.next_update()
            model.zero_grad(set_to_none=True)
            for begin in range(0, 64, 8):
                budget.tick('training_microbatch')
                x = torch.from_numpy(x_np[begin:begin + 8]).to('cuda')
                y = torch.from_numpy(y_np[begin:begin + 8]).to('cuda')
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    logits = model(input_ids=x, use_cache=False, return_dict=True).logits
                loss = torch.nn.functional.cross_entropy(
                    logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1),
                    reduction='sum') / 16384.0
                require(bool(torch.isfinite(loss).item()), 'nonfinite training loss')
                loss.backward()
                del x, y, logits, loss
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0,
                                           error_if_nonfinite=True, foreach=False)
            optimizer.step(update)
            updates += 1
            targets += 16384
            budget.tick('training_update_completed')
        require(updates == optimizer.completed_updates == sampler.updates == 400,
                'fixed update accounting')
        require(targets == sampler.targets == 6553600, 'fixed target accounting')
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        budget.tick('training_completed')
        receipt = {
            'schema_version': 1,
            'status': 'completed',
            'updates': updates,
            'actual_tokens': targets,
            'actual_targets': targets,
            'submission_sha256': submission_sha256,
            'model_revision': MODEL_REVISION,
            'model_files': model_files,
            'train_manifest_sha256': train.manifest_sha256,
            'parameter_elements': optimizer.parameter_elements,
            'persistent_state_elements': optimizer.state_elements,
            'persistent_state_bytes': 4 * optimizer.state_elements,
            'conservative_node_elements_per_sweep': optimizer.node_elements,
            'charged_compute': {
                'unit': 'parameter_target_products',
                'value': optimizer.parameter_elements * targets,
                'is_proxy': True,
            },
            'proxy_budget': {
                'updates': 400,
                'targets_per_update': 16384,
                'targets': 6553600,
                'persistent_state_element_limit': optimizer.state_element_limit,
                'node_element_limit_per_parameter': '8*max(numel,1)+48',
                'node_liveness_policy': 'sum_all_node_results',
            },
            'document_draws': sampler.document_draws,
            'training_loop_elapsed_seconds': time.monotonic() - training_start,
            'scientific_versions': dict(SCIENTIFIC_VERSIONS),
        }
        del optimizer, sampler, x_np, y_np, parameters
    finally:
        if train is not None:
            train.close()
    gc.collect()
    torch.cuda.synchronize()
    budget.tick('return_model')
    receipt['elapsed_seconds'] = budget.elapsed()
    return model, receipt
