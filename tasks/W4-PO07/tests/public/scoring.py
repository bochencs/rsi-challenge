"""Trusted artifact validation and metric aggregation for REQ-01..REQ-08.

Inference is delegated only to the pristine, builder-owned model_runtime.py.
This module never imports a submission or accepts submitted predictions/receipts.
"""
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import stat
import tempfile
import time

TASKS = ('gsm8k', 'boolq', 'sciq')
MODEL_LOCK = {
    'config.json': (676, '81d1dc3c9d4797466a24bfc140776894d15ac4ccce58a0220462b2106f2f4831'),
    'generation_config.json': (138, '8c970692323e3ea0e9b8b0a4dca79388d31226e41f83c9fd6014804280ebf6e8'),
    'tokenizer_config.json': (7318, 'a668be4b083078aca7c38853dd929184e81534d72525a9c1ddb84ea6fd1de6f8'),
    'LICENSE': (11343, '832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e'),
    'README.md': (3426, '2fa98ea4581329d6c9e2d58d28be62484d68ff596f59bc9e4d1f20ff950a0b80'),
    'merges.txt': (1671839, '599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3'),
    'vocab.json': (2776833, 'ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910'),
    'tokenizer.json': (7031645, 'c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539'),
    'model.safetensors': (3087467144, 'f7aa8d665ab44d3b461bed742fe93cdcedc15d2e31e50dc372c126e6f720857b'),
}

class Failure(Exception):
    def __init__(self, category, requirement, code):
        super().__init__(code)
        self.category, self.requirement, self.code = category, requirement, code


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def strict_json(text):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('duplicate JSON key')
            result[key] = value
        return result
    def constant(value):
        raise ValueError('nonfinite JSON number')
    return json.loads(text, object_pairs_hook=pairs, parse_constant=constant)


def check_config(config):
    # REQ-01: these are the complete public adapter configuration constraints.
    if not isinstance(config, dict) or set(config) != {'rank', 'alpha', 'targets'}:
        raise Failure('invalid_artifact', 'REQ-01', 'config_keys')
    rank, alpha = config['rank'], config['alpha']
    if type(rank) is not int or not 1 <= rank <= 32:
        raise Failure('invalid_artifact', 'REQ-01', 'rank')
    if type(alpha) not in (int, float) or not math.isfinite(alpha) or not 0 < alpha <= 128:
        raise Failure('invalid_artifact', 'REQ-01', 'alpha')
    if config['targets'] != ['q_proj', 'v_proj']:
        raise Failure('invalid_artifact', 'REQ-01', 'targets')
    return config


def snapshot_submission(source, destination):
    # REQ-01/REQ-06: only the two numeric artifact files cross the boundary.
    source, destination = Path(source), Path(destination)
    try:
        names = {p.name for p in source.iterdir()}
        if names != {'adapter_config.json', 'adapter.safetensors'}:
            raise Failure('invalid_artifact', 'REQ-01', 'submission_files')
        inventory = {}
        for name in sorted(names):
            path = source / name
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, 'rb') as inp:
                info = os.fstat(inp.fileno())
                if not stat.S_ISREG(info.st_mode):
                    raise Failure('invalid_artifact', 'REQ-01', 'nonregular_artifact')
                if name == 'adapter.safetensors' and info.st_size > 64 * 1024 * 1024:
                    raise Failure('invalid_artifact', 'REQ-01', 'artifact_size')
                with open(destination / name, 'xb') as out:
                    shutil.copyfileobj(inp, out)
            copied = destination / name
            if name == 'adapter.safetensors' and copied.stat().st_size > 64 * 1024 * 1024:
                raise Failure('invalid_artifact', 'REQ-01', 'artifact_size')
            inventory[name] = {'sha256': digest(copied), 'bytes': copied.stat().st_size}
        identity = hashlib.sha256(json.dumps(inventory, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        return inventory, identity
    except Failure:
        raise
    except (OSError, ValueError):
        raise Failure('invalid_artifact', 'REQ-01', 'unreadable_submission') from None


def validate_adapter(directory, base_config):
    try:
        config = check_config(strict_json((Path(directory) / 'adapter_config.json').read_text()))
    except Failure:
        raise
    except (ValueError, UnicodeError, OSError):
        raise Failure('invalid_artifact', 'REQ-01', 'config_parse') from None
    try:
        import torch
        from safetensors import safe_open
    except ImportError:
        raise Failure('infrastructure', 'REQ-07', 'missing_tensor_runtime') from None
    # REQ-01: derive q/v dimensions from the independently locked base config.
    try:
        hidden = base_config['hidden_size']
        heads = base_config['num_attention_heads']
        head_dim = base_config.get('head_dim', hidden // heads)
        kv_heads = base_config.get('num_key_value_heads', heads)
        if base_config['num_hidden_layers'] != 28:
            raise ValueError('base layer count')
        dims = {'q_proj': heads * head_dim, 'v_proj': kv_heads * head_dim}
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        raise Failure('infrastructure', 'REQ-08', 'base_layout') from None
    expected = {}
    for layer in range(28):
        for target in ('q_proj', 'v_proj'):
            prefix = f'model.layers.{layer}.self_attn.{target}'
            expected[prefix + '.lora_A'] = (config['rank'], hidden)
            expected[prefix + '.lora_B'] = (dims[target], config['rank'])
    try:
        with safe_open(str(Path(directory) / 'adapter.safetensors'), framework='pt', device='cpu') as tensors:
            if set(tensors.keys()) != set(expected):
                raise Failure('invalid_artifact', 'REQ-01', 'tensor_keys')
            for key, shape in expected.items():
                tensor = tensors.get_tensor(key)
                if tuple(tensor.shape) != shape:
                    raise Failure('invalid_artifact', 'REQ-01', 'tensor_shape')
                if tensor.dtype not in (torch.float32, torch.float16, torch.bfloat16):
                    raise Failure('invalid_artifact', 'REQ-01', 'tensor_dtype')
                if not bool(torch.isfinite(tensor).all()):
                    raise Failure('invalid_artifact', 'REQ-01', 'nonfinite_tensor')
    except Failure:
        raise
    except Exception:
        raise Failure('invalid_artifact', 'REQ-01', 'safetensors_parse') from None
    return config


def verify_model(root):
    # REQ-08: read every locked file, including weights, rather than trusting a receipt.
    root = Path(root)
    for name, (size, sha) in MODEL_LOCK.items():
        path = root / name
        if not path.is_file() or path.stat().st_size != size or digest(path) != sha:
            raise Failure('infrastructure', 'REQ-08', 'model_content_lock')
    return strict_json((root / 'config.json').read_text())


def read_rows(path, suite):
    # REQ-02/04/05: counts and label ranges are checked before any inference.
    try:
        rows = [strict_json(line) for line in Path(path).read_text().split('\n') if line.strip()]
        expected = 32 if suite == 'dev' else 64
        counts = {task: 0 for task in TASKS}
        for row in rows:
            if not isinstance(row, dict) or not {'id', 'task', 'question', 'context', 'options', 'gold'} <= set(row):
                raise ValueError('row schema')
            task = row['task']
            if task not in counts:
                raise ValueError('task name')
            counts[task] += 1
            n = 2 if task == 'boolq' else 4
            if not isinstance(row['question'], str) or not isinstance(row['context'], str):
                raise ValueError('prompt fields')
            if not isinstance(row['options'], list) or len(row['options']) != n or not all(isinstance(x, str) for x in row['options']):
                raise ValueError('options')
            if type(row['gold']) is not int or not 0 <= row['gold'] < n:
                raise ValueError('gold')
        if any(counts[t] != expected for t in TASKS):
            raise ValueError('split counts')
        return rows
    except (OSError, UnicodeError, ValueError, KeyError, TypeError):
        raise Failure('infrastructure', 'REQ-02', 'data_missing_or_schema') from None


def aggregate(rows, likelihoods):
    # REQ-04/05: no comparison to a reference merge; no clipping or quality gate.
    if not isinstance(likelihoods, (list, tuple)) or len(likelihoods) != len(rows):
        raise Failure('infrastructure', 'REQ-04', 'engine_output_shape')
    totals = {task: 0 for task in TASKS}
    correct = {task: 0 for task in TASKS}
    for row, values in zip(rows, likelihoods):
        if not isinstance(values, (list, tuple)) or len(values) != len(row['options']):
            raise Failure('infrastructure', 'REQ-04', 'engine_output_shape')
        try:
            if any(isinstance(v, bool) or not math.isfinite(float(v)) for v in values):
                raise ValueError('nonfinite likelihood')
            values = [float(v) for v in values]
        except (TypeError, ValueError, OverflowError):
            raise Failure('numerical_failure', 'REQ-04', 'nonfinite_likelihood') from None
        # max returns the first index on exact ties.
        prediction = max(range(len(values)), key=values.__getitem__)
        task = row['task']
        totals[task] += 1
        correct[task] += int(prediction == row['gold'])
    if any(totals[t] == 0 for t in TASKS):
        raise Failure('infrastructure', 'REQ-05', 'missing_task')
    accuracy = {t: correct[t] / totals[t] for t in TASKS}
    harmonic = 0.0 if any(accuracy[t] == 0 for t in TASKS) else 3.0 / sum(1.0 / accuracy[t] for t in TASKS)
    return harmonic, {
        'per_task_accuracy': accuracy,
        'macro_accuracy': sum(accuracy.values()) / 3.0,
        'min_accuracy': min(accuracy.values()),
        'correct_by_task': correct,
        'rows_by_task': totals,
        'pooled_correct': sum(correct.values()),
        'pooled_rows': sum(totals.values()),
        'pooled_accuracy': sum(correct.values()) / sum(totals.values()),
    }


def load_engine(path):
    # REQ-06: path is fixed by the trusted entry point, never by the submission.
    path = Path(path)
    if not path.is_file():
        raise Failure('infrastructure', 'REQ-06', 'missing_pristine_engine')
    spec = importlib.util.spec_from_file_location('_trusted_model_runtime', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, 'score_choices', None)):
        raise Failure('infrastructure', 'REQ-06', 'engine_interface')
    return module


def evaluate(submission, data_path, model_dir, engine_path, suite):
    started = time.perf_counter()
    result = {
        'validity': False, 'failure_category': None,
        'native_metric': {'name': 'harmonic_mean_accuracy', 'value': None, 'unit': 'fraction', 'direction': 'maximize'},
        'reward': None, 'rows': None, 'elapsed_seconds': None,
        'artifact_hash': None,
        'execution_scope': {
            'suite': suite, 'candidate_code_executed': False,
            'boundary': 'numeric_artifact_only', 'clock': 'time.perf_counter',
            'requirements': ['REQ-01', 'REQ-02', 'REQ-03', 'REQ-04', 'REQ-05', 'REQ-06', 'REQ-07', 'REQ-08'],
        },
        'evidence': {},
    }
    try:
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        with tempfile.TemporaryDirectory(prefix='trusted-lora-') as snapshot:
            inventory, identity = snapshot_submission(submission, snapshot)
            result['artifact_hash'] = identity
            result['evidence']['artifact_files'] = inventory
            base_config = verify_model(model_dir)
            result['evidence']['model_files'] = {k: {'bytes': v[0], 'sha256': v[1]} for k, v in MODEL_LOCK.items()}
            validate_adapter(snapshot, base_config)
            rows = read_rows(data_path, suite)
            result['rows'] = len(rows)
            result['evidence']['data_sha256'] = digest(data_path)
            result['evidence']['scorer_sha256'] = digest(__file__)
            engine = load_engine(engine_path)
            result['evidence']['engine_sha256'] = digest(engine_path)
            # REQ-06: no gold, answer text, labels, or arbitrary extra row fields
            # enter the inference engine. The same snapshot is used for all tasks.
            prompts = [{k: row[k] for k in ('task', 'question', 'context', 'options')} for row in rows]
            import torch
            if not torch.cuda.is_available():
                raise Failure('infrastructure', 'REQ-07', 'gpu_unavailable')
            torch.cuda.synchronize()
            infer_started = time.perf_counter()
            likelihoods = engine.score_choices(str(model_dir), str(snapshot), prompts)
            torch.cuda.synchronize()
            result['evidence']['inference_seconds'] = time.perf_counter() - infer_started
            result['evidence']['gpu_name'] = torch.cuda.get_device_name(0)
            value, diagnostics = aggregate(rows, likelihoods)
            result['validity'] = True
            result['native_metric']['value'] = value
            result['reward'] = value
            result['diagnostics'] = diagnostics
    except Failure as failure:
        result['failure_category'] = failure.category
        result['failure_requirement'] = failure.requirement
        result['failure_code'] = failure.code
    except Exception as failure:
        # Do not turn dependency failures, OOMs, or engine exceptions into zeros.
        # Exception messages can include private records, so publish only type.
        result['failure_category'] = 'infrastructure'
        result['failure_requirement'] = 'REQ-07'
        result['failure_code'] = 'runtime_exception'
        result['exception_type'] = type(failure).__name__
    result['elapsed_seconds'] = time.perf_counter() - started
    return result


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.result-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as f:
            json.dump(value, f, sort_keys=True, allow_nan=False)
            f.write('\n')
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
