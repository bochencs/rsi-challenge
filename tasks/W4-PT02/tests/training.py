"""Trusted data-only continual pretraining; intentionally no evaluation or CLI.

Derived from the caller-supplied PT06 scientific recipe. Frozen data, evaluation,
and policy modules are separate caller assets and must remain unchanged.
"""
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import stat
import time

from frozen.data import Dataset
from frozen.policy import _constant, _pairs, normalized_distribution, require, sha256_file


MODEL_FILES = {
    'README.md': (14256, '9a572054d777a1380b67740844abf986e5e077f53e518afbf7dd2193935f4de7'),
    'config.json': (567, '002050231a9b1ec3ac77aa6b9b3bbdc4d923f4068a7dd33b8da72a9bd6ad9a43'),
    'model.safetensors': (166029852, 'ebfa4e2f18696ebd83716a0d39fe2c025f2ff8483f72a83ca59c475692fc9d15'),
    'special_tokens_map.json': (99, '6f50ab5a5a509a1c309d6171f339b196a900dc9c99ad0408ff23bb615fdae7ad'),
    'tokenizer.json': (2113710, 'c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624'),
    'tokenizer_config.json': (396, '70e38394e494931c6f773ba41e19460dd4436526b852207367f04341b4066d3f'),
}
VERSIONS = {
    'torch': '2.7.1+cu128', 'transformers': '4.46.3', 'numpy': '2.2.6',
    'safetensors': '0.4.5', 'tokenizers': '0.20.3',
}
MAX_SUBMISSION_BYTES = 16 * 1024 * 1024


class DeadlineExpired(RuntimeError):
    pass


class Deadline:
    """Retains the caller's absolute deadline, including time spent in audit."""
    def __init__(self, deadline_unix):
        require(type(deadline_unix) in (int, float) and math.isfinite(deadline_unix),
                'finite trusted absolute deadline required')
        self.entry_mono = time.monotonic()
        self.wall_deadline = deadline_unix
        self.mono_deadline = self.entry_mono + deadline_unix - time.time()
        self.tick('entry')

    def tick(self, stage):
        if min(self.wall_deadline - time.time(),
               self.mono_deadline - time.monotonic()) <= 0:
            raise DeadlineExpired('original trusted deadline reached: ' + stage)


def load_weights(path, n, budget):
    """Read once, hash exactly those bytes, and never execute submission content."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as stream:
        info = os.fstat(stream.fileno())
        require(stat.S_ISREG(info.st_mode), 'submission must be a regular file')
        require(info.st_size <= MAX_SUBMISSION_BYTES, 'submission exceeds 16 MiB')
        raw = stream.read(MAX_SUBMISSION_BYTES + 1)
    budget.tick('submission_read')
    require(len(raw) <= MAX_SUBMISSION_BYTES, 'submission exceeds 16 MiB')
    value = json.loads(raw.decode('utf-8'), object_pairs_hook=_pairs,
                       parse_constant=_constant)
    require(type(value) is dict and set(value) == {'schema_version', 'weights'},
            'submission keys must be schema_version and weights')
    require(type(value['schema_version']) is int and value['schema_version'] == 1,
            'schema_version must be integer 1')
    weights = value['weights']
    require(type(weights) is list and len(weights) == n, 'weight array length')
    converted = []
    for item in weights:
        require(type(item) in (int, float), 'weight must be a JSON number')
        try:
            number = float(item)
        except (ValueError, OverflowError) as error:
            raise ValueError('weight not representable in FP64') from error
        require(math.isfinite(number) and 0 <= number <= 100, 'weight outside [0,100]')
        converted.append(number)
    require(any(w > 0 for w in converted), 'positive total weight required')
    budget.tick('submission_validated')
    return converted, hashlib.sha256(raw).hexdigest()


def learning_rate(update):
    require(type(update) is int and 1 <= update <= 400, 'update index')
    if update <= 20:
        return 3e-5 * update / 20
    return 3e-6 + 0.5 * (3e-5 - 3e-6) * (1 + math.cos(math.pi * (update - 20) / 380))


class Sampler:
    def __init__(self, dataset, weights, seed):
        import numpy as np
        self.np = np
        self.dataset = dataset
        self.indices, self.cdf = normalized_distribution(weights)
        self.rng = np.random.Generator(np.random.PCG64(seed))
        self.actual_tokens = 0
        self.completed_updates = 0

    def draw_document(self):
        slot = int(self.np.searchsorted(self.cdf, self.rng.random(), side='right'))
        require(slot < len(self.indices), 'CDF draw escaped distribution')
        return self.dataset.document(int(self.indices[slot]))

    def sequence(self):
        np = self.np
        sequence = np.empty(257, dtype=np.int64)
        used = 0
        content = self.draw_document()
        offset = int(self.rng.integers(0, len(content)))
        while used < 257:
            take = min(257 - used, len(content) - offset)
            sequence[used:used + take] = content[offset:offset + take]
            used += take
            if used == 257:
                break
            sequence[used] = 0
            used += 1
            if used == 257:
                break
            content = self.draw_document()
            offset = 0
        return sequence

    def next_update(self):
        batch = self.np.empty((64, 257), dtype=self.np.int64)
        for index in range(64):
            batch[index] = self.sequence()
        self.completed_updates += 1
        self.actual_tokens += 16384
        return batch[:, :-1].copy(), batch[:, 1:].copy()


def run_training(*, model_root, train_root, submission_path, seed, deadline_unix):
    """Return (freshly adapted model, measured receipt), without evaluation.

    The host supplies trusted roots, seed, and original absolute deadline. No
    submitted module or checkpoint is imported, and no evaluation root exists
    in this interface. Exceptions propagate rather than becoming numeric scores.
    """
    budget = Deadline(deadline_unix)
    require(type(seed) is int and 0 <= seed < 2 ** 64, 'trusted uint64 seed required')
    for package, expected in VERSIONS.items():
        require(importlib.metadata.version(package) == expected,
                'runtime version mismatch: ' + package)
    model_root = Path(model_root)
    for name, (size, digest) in MODEL_FILES.items():
        path = model_root / name
        require(path.stat().st_size == size, 'model byte count: ' + name)
        require(sha256_file(path, budget.tick) == digest, 'model checksum: ' + name)
    budget.tick('model_audit_complete')
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM

    torch.set_num_threads(8)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    require(torch.cuda.is_available(), 'qualified CUDA device unavailable')
    require(torch.cuda.is_bf16_supported(), 'CUDA BF16 unavailable')
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    train = None
    optimizer = None
    model = None
    try:
        train = Dataset(train_root, tick=budget.tick)
        require(train.manifest['split'] == 'train', 'training split required')
        weights, submission_hash = load_weights(submission_path, len(train.rows), budget)
        sampler = Sampler(train, weights, seed)
        budget.tick('fresh_base_load')
        model = AutoModelForCausalLM.from_pretrained(
            str(model_root), local_files_only=True, use_safetensors=True,
            trust_remote_code=False, attn_implementation='eager',
            torch_dtype=torch.float32)
        model.config.use_cache = False
        model.to('cuda')
        require(all(p.dtype == torch.float32 for p in model.parameters()), 'FP32 parameters')
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=3e-5, betas=(0.9, 0.95), eps=1e-8,
            weight_decay=0.1, fused=False, foreach=False)
        model.train()
        updates = 0
        for update in range(1, 401):
            budget.tick('training_update')
            x_np, y_np = sampler.next_update()
            optimizer.zero_grad(set_to_none=True)
            for group in optimizer.param_groups:
                group['lr'] = learning_rate(update)
            for begin in range(0, 64, 8):
                budget.tick('training_microbatch')
                x = torch.from_numpy(x_np[begin:begin + 8]).to('cuda')
                y = torch.from_numpy(y_np[begin:begin + 8]).to('cuda')
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    logits = model(input_ids=x, use_cache=False, return_dict=True).logits
                loss = F.cross_entropy(
                    logits.float().reshape(-1, logits.shape[-1]),
                    y.reshape(-1), reduction='sum') / 16384
                require(bool(torch.isfinite(loss).item()), 'nonfinite training loss')
                loss.backward()
                del x, y, logits, loss
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True, foreach=False)
            optimizer.step()
            updates += 1
            budget.tick('training_update_completed')
        optimizer.zero_grad(set_to_none=True)
        require(updates == sampler.completed_updates == 400, 'update accounting')
        require(sampler.actual_tokens == 6553600, 'target accounting')
        train_hash = train.manifest_sha256
        actual_tokens = sampler.actual_tokens
        del sampler, x_np, y_np
    finally:
        optimizer = None
        if train is not None:
            train.close()
    torch.cuda.synchronize()
    budget.tick('training_completed')
    receipt = {
        'schema_version': 1,
        'updates': updates,
        'actual_tokens': actual_tokens,
        'charged_compute': {'unit': 'training_target_tokens', 'value': actual_tokens},
        'elapsed_seconds': time.monotonic() - budget.entry_mono,
        'submission_sha256': submission_hash,
        'train_manifest_sha256': train_hash,
        'model_revision': 'a39f36b100fe8a5377810d56c3f4789b9c53ac42',
    }
    return model, receipt
