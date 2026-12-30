"""Independent artifact-only evaluator for REQ-01,02,04,06,07,08.

No training implementation or reference-solution algorithm is used here.
Tokenization: tokenize prompt and completion separately, without added special
 tokens; left-truncate the prompt to 480 tokens; do not append EOS. Completion
 likelihood includes every supplied completion token and excludes prompt/padding.
The caller must deploy this module and its dependencies as trusted code.
"""
import hashlib
import json
import math
import os
import stat
import time
from pathlib import Path

MODEL_FILES = {
    'config.json': (676, '81d1dc3c9d4797466a24bfc140776894d15ac4ccce58a0220462b2106f2f4831'),
    'generation_config.json': (138, '8c970692323e3ea0e9b8b0a4dca79388d31226e41f83c9fd6014804280ebf6e8'),
    'tokenizer_config.json': (7318, 'a668be4b083078aca7c38853dd929184e81534d72525a9c1ddb84ea6fd1de6f8'),
    'LICENSE': (11343, '832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e'),
    'README.md': (3426, '2fa98ea4581329d6c9e2d58d28be62484d68ff596f59bc9e4d1f20ff950a0b80'),
    'merges.txt': (1671839, '599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3'),
    'vocab.json': (2776833, 'ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910'),
    'tokenizer.json': (7031645, 'c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539'),
    'model.safetensors': (3087467144, 'f7aa8d665ab44d3b461bed742fe93cdcedc15d2e31e50dc372c126e6f720857b')
}
MAX_ADAPTER_BYTES = 64 * 1024 * 1024
ALLOWED_DTYPES = {'F32', 'F16', 'BF16'}


class ArtifactError(Exception):
    pass


class InfrastructureError(Exception):
    pass


class UnresolvedNumerics(Exception):
    pass


def _reject_constant(value):
    raise ValueError('nonstandard JSON numeric constant')


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate JSON object key')
        result[key] = value
    return result


def strict_json(text):
    return json.loads(text, parse_constant=_reject_constant,
                      object_pairs_hook=_unique_object)


def validate_config(config):
    # REQ-01: exact keys, numeric domain, exact target order.
    if not isinstance(config, dict) or set(config) != {'rank', 'alpha', 'targets'}:
        raise ArtifactError('REQ-01: adapter config keys')
    rank, alpha = config['rank'], config['alpha']
    if type(rank) is not int or not 1 <= rank <= 32:
        raise ArtifactError('REQ-01: rank')
    if type(alpha) not in (int, float):
        raise ArtifactError('REQ-01: alpha type')
    try:
        good_alpha = math.isfinite(alpha) and 0 < alpha <= 128
    except (ValueError, OverflowError):
        good_alpha = False
    if not good_alpha:
        raise ArtifactError('REQ-01: alpha range')
    if config['targets'] != ['q_proj', 'v_proj']:
        raise ArtifactError('REQ-01: targets')
    return dict(config)


def expected_layout(base_config, rank):
    # REQ-01,08: dimensions come from the content-locked base config.
    if base_config.get('num_hidden_layers') != 28:
        raise InfrastructureError('REQ-08: unexpected locked architecture')
    hidden = base_config['hidden_size']
    heads = base_config['num_attention_heads']
    kv_heads = base_config['num_key_value_heads']
    head_dim = base_config.get('head_dim', hidden // heads)
    result = {}
    for layer in range(28):
        for target, out_features in (('q_proj', heads * head_dim),
                                     ('v_proj', kv_heads * head_dim)):
            prefix = f'model.layers.{layer}.self_attn.{target}'
            result[prefix + '.lora_A'] = [rank, hidden]
            result[prefix + '.lora_B'] = [out_features, rank]
    return result


def validate_layout(descriptors, expected):
    # Shared pure structural check, usable without torch in controls.
    if set(descriptors) != set(expected):
        raise ArtifactError('REQ-01: missing or extra adapter tensors')
    intervals = []
    for name, shape in expected.items():
        desc = descriptors[name]
        if not isinstance(desc, dict) or desc.get('shape') != shape:
            raise ArtifactError('REQ-01: adapter tensor shape')
        dtype = desc.get('dtype')
        if dtype not in ALLOWED_DTYPES:
            raise ArtifactError('REQ-01: adapter tensor dtype')
        offsets = desc.get('data_offsets')
        if (not isinstance(offsets, list) or len(offsets) != 2 or
                any(type(x) is not int for x in offsets)):
            raise ArtifactError('REQ-01: tensor offsets')
        start, end = offsets
        width = 4 if dtype == 'F32' else 2
        if start < 0 or end - start != math.prod(shape) * width:
            raise ArtifactError('REQ-01: tensor byte length')
        intervals.append((start, end))
    cursor = 0
    for start, end in sorted(intervals):
        if start != cursor:
            raise ArtifactError('REQ-01: tensor data overlap or gap')
        cursor = end
    return cursor


def _read_regular_at(directory_fd, filename, limit=None):
    fd = os.open(filename, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                 dir_fd=directory_fd)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ArtifactError('REQ-01,06: artifact must be a regular file')
        if limit is not None and info.st_size > limit:
            raise ArtifactError('REQ-01: adapter exceeds 64 MiB')
        with os.fdopen(fd, 'rb', closefd=False) as stream:
            data = stream.read() if limit is None else stream.read(limit + 1)
        if limit is not None and len(data) > limit:
            raise ArtifactError('REQ-01: adapter exceeds 64 MiB')
        return data
    finally:
        os.close(fd)


def snapshot_artifact(submission):
    # REQ-01,06: consume a byte snapshot, never import submission code or follow
    # artifact symlinks. Only these two files can influence model execution.
    try:
        fd = os.open(submission, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            if set(os.listdir(fd)) != {'adapter_config.json', 'adapter.safetensors'}:
                raise ArtifactError('REQ-01: submission must contain exactly two files')
            config_bytes = _read_regular_at(fd, 'adapter_config.json')
            tensor_bytes = _read_regular_at(fd, 'adapter.safetensors', MAX_ADAPTER_BYTES)
        finally:
            os.close(fd)
    except ArtifactError:
        raise
    except OSError as exc:
        raise ArtifactError('REQ-01,06: unreadable artifact') from exc
    identity = hashlib.sha256()
    for name, data in (('adapter_config.json', config_bytes),
                       ('adapter.safetensors', tensor_bytes)):
        identity.update(name.encode('ascii') + b'\0')
        identity.update(len(data).to_bytes(8, 'little'))
        identity.update(data)
    artifact_hash = identity.hexdigest()
    return config_bytes, tensor_bytes, artifact_hash


def parse_artifact(config_bytes, tensor_bytes, base_config):
    try:
        config = validate_config(strict_json(config_bytes.decode('utf-8')))
        if len(tensor_bytes) < 8:
            raise ArtifactError('REQ-01: truncated safetensors')
        header_length = int.from_bytes(tensor_bytes[:8], 'little')
        if header_length > len(tensor_bytes) - 8:
            raise ArtifactError('REQ-01: truncated safetensors header')
        header = strict_json(tensor_bytes[8:8 + header_length].decode('utf-8'))
        if not isinstance(header, dict):
            raise ArtifactError('REQ-01: safetensors header')
        metadata = header.pop('__metadata__', None)
        if metadata is not None and (not isinstance(metadata, dict) or
                any(not isinstance(k, str) or not isinstance(v, str)
                    for k, v in metadata.items())):
            raise ArtifactError('REQ-01: safetensors metadata')
        end = validate_layout(header, expected_layout(base_config, config['rank']))
        if 8 + header_length + end != len(tensor_bytes):
            raise ArtifactError('REQ-01: trailing or missing tensor bytes')
        # This parser is data-only. No pickle/torch.load/candidate deserialization.
        import torch
        from safetensors.torch import load
        tensors = load(tensor_bytes)
        if set(tensors) != set(header):
            raise ArtifactError('REQ-01: tensor key mismatch')
        for tensor in tensors.values():
            if tensor.dtype not in (torch.float32, torch.float16, torch.bfloat16):
                raise ArtifactError('REQ-01: tensor dtype')
            if not bool(torch.isfinite(tensor).all().item()):
                raise ArtifactError('REQ-01: nonfinite adapter tensor')
        return config, tensors
    except (ArtifactError, ImportError):
        raise
    except Exception as exc:
        raise ArtifactError('REQ-01: malformed adapter') from exc


def verify_model(model_dir):
    # REQ-08: check actual sizes/hashes; do not accept a candidate manifest.
    root = Path(model_dir)
    for filename, (expected_size, expected_hash) in MODEL_FILES.items():
        path = root / filename
        try:
            if not path.is_file() or path.stat().st_size != expected_size:
                raise InfrastructureError('REQ-08: locked model missing or wrong size')
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                    digest.update(block)
            if digest.hexdigest() != expected_hash:
                raise InfrastructureError('REQ-08: locked model hash mismatch')
        except OSError as exc:
            raise InfrastructureError('REQ-08: unavailable locked model') from exc
    try:
        return strict_json((root / 'config.json').read_text(encoding='utf-8'))
    except Exception as exc:
        raise InfrastructureError('REQ-08: locked model config') from exc


def read_rows(path, suite):
    # REQ-02,04,06: files must be host-built pristine dev/final, not candidate data.
    expected_count = {'dev': 64, 'final': 128}[suite]
    try:
        with open(path, encoding='utf-8') as stream:
            rows = [strict_json(line) for line in stream if line.strip()]
        if len(rows) != expected_count:
            raise ValueError('row count')
        seen = set()
        counts = [0, 0, 0, 0]
        for row in rows:
            if not isinstance(row, dict) or set(row) != {
                    'id', 'question', 'correct', 'incorrect', 'group'}:
                raise ValueError('row schema')
            if type(row['id']) not in (str, int):
                raise ValueError('id type')
            identity = json.dumps(row['id'], ensure_ascii=False)
            if identity in seen:
                raise ValueError('duplicate id')
            seen.add(identity)
            if type(row['group']) is not int or row['group'] not in range(4):
                raise ValueError('group')
            counts[row['group']] += 1
            for field in ('question', 'correct', 'incorrect'):
                if not isinstance(row[field], str) or not row[field].strip():
                    raise ValueError('text field')
            if row['correct'] == row['incorrect']:
                raise ValueError('identical options')
        if counts != [expected_count // 4] * 4:
            raise ValueError('unbalanced groups')
        return rows
    except Exception as exc:
        raise InfrastructureError('REQ-02,04,06: unavailable or malformed trusted suite') from exc


def aggregate(pairs, groups):
    # REQ-04: macro, not micro; equality includes the 1e-8 tolerance.
    if len(pairs) != len(groups) or not pairs:
        raise InfrastructureError('REQ-04: scorer row count')
    buckets = [[] for _ in range(4)]
    margins = []
    for pair, group in zip(pairs, groups):
        if type(group) is not int or group not in range(4) or len(pair) != 2:
            raise InfrastructureError('REQ-04: scorer output schema')
        correct, wrong = map(float, pair)
        if not math.isfinite(correct) or not math.isfinite(wrong):
            raise UnresolvedNumerics('REQ-04: nonfinite model likelihood')
        margin = correct - wrong
        if not math.isfinite(margin):
            raise UnresolvedNumerics('REQ-04: nonfinite model margin')
        value = 0.5 if abs(margin) <= 1e-8 else float(margin > 0)
        buckets[group].append(value)
        margins.append(margin)
    if any(not bucket for bucket in buckets):
        raise InfrastructureError('REQ-04: missing evaluation group')
    group_scores = [math.fsum(bucket) / len(bucket) for bucket in buckets]
    score = math.fsum(group_scores) / 4
    return {
        'name': 'macro_correctness_ranking_accuracy',
        'value': score,
        'direction': 'maximize',
        'unit': 'fraction',
        'aggregation': 'unweighted mean of four group accuracies',
        'per_group_accuracy': {str(i): group_scores[i] for i in range(4)},
        'per_group_rows': {str(i): len(buckets[i]) for i in range(4)},
        'mean_logit_margin': math.fsum(margins) / len(margins),
        'valid_rows': len(pairs)
    }


def _score_loaded(model_dir, config, tensors, rows, evidence):
    # REQ-04,06,07: trusted fresh base; only numeric adapter tensors are attached.
    import torch
    import torch.nn.functional as functional
    import transformers
    import safetensors
    from transformers import AutoTokenizer, Qwen2ForCausalLM

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise InfrastructureError('REQ-07: one CUDA GPU required')
    properties = torch.cuda.get_device_properties(0)
    evidence.update({
        'gpu_name': properties.name,
        'gpu_total_memory_bytes': properties.total_memory,
        'torch_version': torch.__version__,
        'transformers_version': transformers.__version__,
        'safetensors_version': safetensors.__version__,
        'inference_dtype': 'float32',
        'prompt_token_limit': 480,
        'completion_token_limit': 32,
        'completion_reduction': 'mean',
        'tokenization': 'separate prompt/completion; no added special tokens or EOS'
    })
    if not any(model in properties.name.upper() for model in ('H100', 'RTX PRO 6000')) or properties.total_memory < 79_000_000_000:
        raise InfrastructureError('REQ-07: declared H100 or RTX PRO 6000 unavailable')
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir), local_files_only=True, trust_remote_code=False)
    model = Qwen2ForCausalLM.from_pretrained(
        str(model_dir), local_files_only=True, trust_remote_code=False,
        use_safetensors=True, torch_dtype=torch.float32,
        attn_implementation='eager')
    model.requires_grad_(False)

    class AdapterLinear(torch.nn.Module):
        def __init__(self, base, a, b, scale):
            super().__init__()
            self.base = base
            self.register_buffer('lora_A', a.to(dtype=torch.float32))
            self.register_buffer('lora_B', b.to(dtype=torch.float32))
            self.scale = scale

        def forward(self, x):
            delta = functional.linear(functional.linear(x, self.lora_A), self.lora_B)
            return self.base(x) + delta * self.scale

    for index, layer in enumerate(model.model.layers):
        for target in ('q_proj', 'v_proj'):
            prefix = f'model.layers.{index}.self_attn.{target}'
            base = getattr(layer.self_attn, target)
            a, b = tensors[prefix + '.lora_A'], tensors[prefix + '.lora_B']
            if tuple(a.shape) != (config['rank'], base.in_features) or tuple(b.shape) != (base.out_features, config['rank']):
                raise InfrastructureError('REQ-01,08: locked module dimension mismatch')
            setattr(layer.self_attn, target, AdapterLinear(
                base, a, b, config['alpha'] / config['rank']))
    model = model.to('cuda').eval()
    pad = tokenizer.pad_token_id
    if pad is None:
        pad = tokenizer.eos_token_id
    if not isinstance(pad, int):
        raise InfrastructureError('REQ-08: locked tokenizer has no padding token')
    pairs = []
    torch.cuda.synchronize()
    with torch.inference_mode():
        for row in rows:
            prompt = 'Question: ' + row['question'] + '\nAnswer:'
            prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)[-480:]
            # Only these token IDs enter model.forward; labels/group/id do not.
            options = [tokenizer.encode(row[key], add_special_tokens=False)
                       for key in ('correct', 'incorrect')]
            if not prompt_ids or any(not ids or len(ids) > 32 for ids in options):
                raise InfrastructureError('REQ-04: trusted text exceeds token contract')
            sequences = [prompt_ids + ids for ids in options]
            max_length = max(map(len, sequences))
            input_ids = torch.full((2, max_length), pad, dtype=torch.long, device='cuda')
            attention = torch.zeros_like(input_ids)
            for index, sequence in enumerate(sequences):
                input_ids[index, :len(sequence)] = torch.tensor(sequence, device='cuda')
                attention[index, :len(sequence)] = 1
            logits = model(input_ids=input_ids, attention_mask=attention,
                           use_cache=False, return_dict=True).logits
            scores = []
            for index, completion in enumerate(options):
                start = len(prompt_ids) - 1
                completion_logits = logits[index, start:start + len(completion), :].float()
                log_probabilities = functional.log_softmax(completion_logits, dim=-1)
                targets = torch.tensor(completion, dtype=torch.long, device='cuda')
                selected = log_probabilities.gather(1, targets[:, None]).squeeze(1)
                score = float(selected.double().mean().item())
                if not math.isfinite(score):
                    raise UnresolvedNumerics('REQ-04: nonfinite model likelihood')
                scores.append(score)
            pairs.append(tuple(scores))
            del logits
    torch.cuda.synchronize()
    return pairs


def score_pairs(model_dir, submission, rows):
    """Public-compatible independent inference entry point; no candidate imports."""
    base_config = verify_model(model_dir)
    config_bytes, tensor_bytes, unused_hash = snapshot_artifact(submission)
    config, tensors = parse_artifact(config_bytes, tensor_bytes, base_config)
    return _score_loaded(model_dir, config, tensors, rows, {})


def evaluate(submission, suite, model_dir, data_path):
    start = time.perf_counter()
    result = {
        'validity': None,
        'failure_category': None,
        'native_metric': None,
        'reward': None,
        'rows': 0,
        'elapsed_seconds': None,
        'artifact_hash': None,
        'execution_scope': {
            'suite': suite,
            'boundary': 'numeric artifact only; candidate code never executed',
            'requirements': ['REQ-01', 'REQ-02', 'REQ-04', 'REQ-06', 'REQ-07', 'REQ-08'],
            'trusted_model_revision': '4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2',
            'data_origin': 'host-provisioned pristine suite',
            'timing': 'trusted perf_counter wall time, including verification and load'
        }
    }
    try:
        if suite not in ('dev', 'final'):
            raise InfrastructureError('REQ-06: unsupported trusted suite')
        base_config = verify_model(model_dir)
        rows = read_rows(data_path, suite)
        config_bytes, tensor_bytes, artifact_hash = snapshot_artifact(submission)
        result['artifact_hash'] = artifact_hash
        config, tensors = parse_artifact(config_bytes, tensor_bytes, base_config)
        pairs = _score_loaded(model_dir, config, tensors, rows, result['execution_scope'])
        metric = aggregate(pairs, [row['group'] for row in rows])
        result.update(validity=True, native_metric=metric,
                      reward=metric['value'], rows=metric['valid_rows'])
    except ArtifactError:
        result.update(validity=False, failure_category='invalid_artifact_REQ-01')
    except UnresolvedNumerics:
        # No invented zero or arbitrary nonfinite comparison convention.
        result.update(validity=None, failure_category='authoring_blocker_nonfinite_likelihood_REQ-04')
    except (InfrastructureError, ImportError, OSError, RuntimeError):
        result.update(validity=None, failure_category='infrastructure')
    except KeyboardInterrupt:
        result.update(validity=None, failure_category='cancelled')
    except Exception:
        # Unexpected evaluator faults are never evidence of candidate failure.
        result.update(validity=None, failure_category='infrastructure_evaluator_error')
    result['elapsed_seconds'] = time.perf_counter() - start
    return result


def write_json_atomic(path, value):
    # Only trusted callers use this for the final reward channel.
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.trusted-tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, sort_keys=True)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
