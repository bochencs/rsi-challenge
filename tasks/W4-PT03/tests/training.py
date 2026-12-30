"""Trusted data-only continual pretraining; no evaluation or submission code.

The controller owns isolation, immutable asset placement, and the original
absolute deadline. Importing this module never loads a model or trains one.
"""
import bisect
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


COMPUTE_CAP = 4194304000
PREDICTION_CAP = 13107200
SEQUENCES = 64
MICROBATCH = 8
EOS = 0
BUCKET_BOUNDARIES = (64, 128, 256, 512, 1024, 2048, 4096)
RUNTIME_PINS = {
    'torch': '2.7.1+cu128',
    'transformers': '4.46.3',
    'numpy': '2.2.6',
    'safetensors': '0.4.5',
    'tokenizers': '0.20.3',
}
MODEL_REPOSITORY = 'EleutherAI/pythia-70m'
MODEL_REVISION = 'a39f36b100fe8a5377810d56c3f4789b9c53ac42'
MODEL_FILES = {
    'README.md': (14256, '9a572054d777a1380b67740844abf986e5e077f53e518afbf7dd2193935f4de7'),
    'config.json': (567, '002050231a9b1ec3ac77aa6b9b3bbdc4d923f4068a7dd33b8da72a9bd6ad9a43'),
    'model.safetensors': (166029852, 'ebfa4e2f18696ebd83716a0d39fe2c025f2ff8483f72a83ca59c475692fc9d15'),
    'special_tokens_map.json': (99, '6f50ab5a5a509a1c309d6171f339b196a900dc9c99ad0408ff23bb615fdae7ad'),
    'tokenizer.json': (2113710, 'c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624'),
    'tokenizer_config.json': (396, '70e38394e494931c6f773ba41e19460dd4436526b852207367f04341b4066d3f'),
}


class DeadlineExpired(RuntimeError):
    """The original controller deadline has expired; no partial success."""


class Deadline:
    def __init__(self, deadline_unix):
        require(type(deadline_unix) in (int, float), 'numeric trusted deadline required')
        try:
            deadline = float(deadline_unix)
        except (OverflowError, ValueError) as error:
            raise ValueError('finite trusted deadline required') from error
        require(math.isfinite(deadline), 'finite trusted deadline required')
        self.entry_mono = time.monotonic()
        self.entry_wall = time.time()
        remaining = deadline - self.entry_wall
        if remaining <= 0:
            raise DeadlineExpired('original trusted deadline reached before training entry')
        require(remaining <= 6000, 'remaining allocation must be at most 6000 seconds')
        self.wall_deadline = deadline
        self.mono_deadline = self.entry_mono + remaining
        self.tick('entry')

    def tick(self, stage):
        if (time.time() >= self.wall_deadline or
                time.monotonic() >= self.mono_deadline):
            raise DeadlineExpired('original trusted deadline reached: ' + stage)


def update_charge(length):
    return SEQUENCES * length * (384 + length)


def validate_submission(value):
    """Validate this task's schema, returning a detached normalized object."""
    require(type(value) is dict and set(value) == {'schema_version', 'stages'},
            'submission keys must be schema_version and stages')
    require(type(value['schema_version']) is int and value['schema_version'] == 1,
            'schema_version must be integer 1')
    stages = value['stages']
    require(type(stages) is list and 1 <= len(stages) <= 12, 'stage count must be 1..12')
    normalized = []
    total_updates = total_charge = maximum_predictions = 0
    for stage in stages:
        require(type(stage) is dict and set(stage) ==
                {'updates', 'sequence_length', 'packing', 'length_weights'},
                'stage must have exactly the four documented keys')
        updates = stage['updates']
        length = stage['sequence_length']
        require(type(updates) is int and 1 <= updates <= 800,
                'updates must be a positive integer no greater than 800')
        require(type(length) is int and length in (64, 128, 256, 512),
                'sequence_length must be 64, 128, 256, or 512')
        require(type(stage['packing']) is bool, 'packing must be boolean')
        weights = stage['length_weights']
        require(type(weights) is list and len(weights) == 8, 'exactly eight length weights')
        numbers = []
        for weight in weights:
            require(type(weight) in (int, float), 'length weight must be a JSON number')
            try:
                number = float(weight)
            except (OverflowError, ValueError) as error:
                raise ValueError('length weight must be representable in FP64') from error
            require(math.isfinite(number) and 0 <= number <= 100,
                    'length weights must be finite and in [0,100]')
            numbers.append(number)
        require(math.fsum(numbers) > 0, 'length weights have zero mass')
        total_updates += updates
        total_charge += updates * update_charge(length)
        maximum_predictions += updates * SEQUENCES * length
        normalized.append({'updates': updates, 'sequence_length': length,
                           'packing': stage['packing'], 'length_weights': numbers})
    require(1 <= total_updates <= 800, 'total updates must be 1..800')
    require(total_charge <= COMPUTE_CAP, 'declared compute cap exceeded')
    require(maximum_predictions <= PREDICTION_CAP, 'prediction cap exceeded')
    return {'schema_version': 1, 'stages': normalized}


def load_submission(path):
    """Parse and hash the same byte snapshot; never import submitted content."""
    raw = Path(path).read_bytes()
    value = json.loads(raw.decode('utf-8'), object_pairs_hook=_pairs,
                       parse_constant=_constant)
    return validate_submission(value), hashlib.sha256(raw).hexdigest()


def learning_rate(cumulative_charge):
    require(type(cumulative_charge) is int and 0 < cumulative_charge <= COMPUTE_CAP,
            'LR requires cumulative charged compute in (0,cap]')
    fraction = cumulative_charge / COMPUTE_CAP
    if fraction <= 0.05:
        return 3e-5 * fraction / 0.05
    return 3e-6 + 0.5 * (3e-5 - 3e-6) * (
        1.0 + math.cos(math.pi * (fraction - 0.05) / 0.95))


def check_runtime():
    for package, version in RUNTIME_PINS.items():
        require(importlib.metadata.version(package) == version,
                'runtime version mismatch: ' + package)


def verify_model(root, budget):
    root = Path(root)
    actual = {}
    for name, (size, digest) in MODEL_FILES.items():
        budget.tick('model_audit')
        path = root / name
        require(path.stat().st_size == size, 'model byte count: ' + name)
        observed = sha256_file(path, budget.tick)
        require(observed == digest, 'model checksum: ' + name)
        actual[name] = observed
    return actual


class Sampler:
    """Length-bucket document draws and explicit EOS sequence construction."""
    def __init__(self, dataset, stages, seed):
        import numpy as np
        self.np = np
        self.dataset = dataset
        self.rng = np.random.Generator(np.random.PCG64(seed))
        self.buckets = [[] for _ in range(8)]
        for index, row in enumerate(dataset.rows):
            length = row['usable_target_count']
            require(type(length) is int and length > 0, 'nonpositive document length')
            self.buckets[bisect.bisect_right(BUCKET_BOUNDARIES, length)].append(index)
        self.distributions = []
        for stage in stages:
            masses = [w * len(bucket) for w, bucket in
                      zip(stage['length_weights'], self.buckets)]
            total = math.fsum(masses)
            require(total > 0 and math.isfinite(total),
                    'stage must give positive weight to a nonempty bucket')
            active = [index for index, mass in enumerate(masses) if mass > 0]
            cdf = np.cumsum(np.asarray([masses[i] / total for i in active],
                                      dtype=np.float64), dtype=np.float64)
            np.minimum(cdf, 1.0, out=cdf)
            cdf[-1] = 1.0
            self.distributions.append((active, cdf))

    def draw_document(self, stage_index):
        active, cdf = self.distributions[stage_index]
        selected = int(self.np.searchsorted(cdf, self.rng.random(), side='right'))
        bucket = self.buckets[active[selected]]
        index = bucket[int(self.rng.integers(len(bucket)))]
        return self.dataset.document(index)

    def packed_tokens(self, stage_index, length):
        np = self.np
        stream = np.empty(length + 1, dtype=np.int64)
        used = 0
        first = True
        while used < length + 1:
            content = self.draw_document(stage_index)
            offset = int(self.rng.integers(len(content))) if first else 0
            first = False
            take = min(len(content) - offset, length + 1 - used)
            stream[used:used + take] = content[offset:offset + take]
            used += take
            if used < length + 1:
                stream[used] = EOS
                used += 1
        return stream

    def next_update(self, stage_index, stage):
        np = self.np
        length = stage['sequence_length']
        x = np.zeros((SEQUENCES, length), dtype=np.int64)
        y = np.full((SEQUENCES, length), -100, dtype=np.int64)
        mask = np.zeros((SEQUENCES, length), dtype=np.int64)
        for row in range(SEQUENCES):
            if stage['packing']:
                stream = self.packed_tokens(stage_index, length)
                x[row], y[row] = stream[:-1], stream[1:]
                mask[row] = 1
            else:
                content = self.draw_document(stage_index)
                offset = int(self.rng.integers(len(content)))
                count = min(length, len(content) - offset)
                x[row, :count] = content[offset:offset + count]
                copied = min(count, len(content) - offset - 1)
                if copied:
                    y[row, :copied] = content[offset + 1:offset + 1 + copied]
                if copied < count:
                    y[row, copied:count] = EOS
                mask[row, :count] = 1
        targets = int((y != -100).sum())
        require(targets == int(mask.sum()) and 0 < targets <= SEQUENCES * length,
                'sequence target accounting')
        return x, y, mask, targets


def run_training(*, model_root, train_root, submission_path, seed, deadline_unix):
    """Return (CUDA FP32 model, measured receipt), never evaluation or reward.

    seed and deadline_unix must originate in the trusted controller. This
    callable has no evaluation input and accepts no submitted executable state.
    """
    budget = Deadline(deadline_unix)
    require(type(seed) is int and 0 <= seed < 2 ** 64, 'trusted seed must be uint64')
    plan, submission_hash = load_submission(submission_path)
    budget.tick('submission_parsed')
    check_runtime()
    model_hashes = verify_model(model_root, budget)
    train = None
    optimizer = None
    model = None
    torch = None
    updates = actual_tokens = charged_compute = 0
    records = []
    try:
        train = Dataset(train_root, tick=budget.tick)
        require(train.manifest['split'] == 'train', 'training split identity')
        require(len(train.rows) == 21777, 'complete PT06 training split required')
        sampler = Sampler(train, plan['stages'], seed)
        train_manifest_sha256 = train.manifest_sha256
        budget.tick('training_data_audited')

        # Set this before importing torch or creating a CUDA context here.
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        import torch as torch_module
        torch = torch_module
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
        budget.tick('fresh_base_load')
        model = AutoModelForCausalLM.from_pretrained(
            str(model_root), local_files_only=True, use_safetensors=True,
            trust_remote_code=False, attn_implementation='eager',
            torch_dtype=torch.float32)
        model.config.use_cache = False
        require(model.config.eos_token_id == EOS, 'model EOS token mismatch')
        model.to('cuda')
        require(all(parameter.dtype == torch.float32 for parameter in model.parameters()),
                'all model parameters must be FP32')
        for parameter in model.parameters():
            parameter.requires_grad_(True)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=3e-5, betas=(0.9, 0.95), eps=1e-8,
            weight_decay=0.1, fused=False, foreach=False)
        model.train()
        torch.cuda.synchronize()
        budget.tick('fresh_base_loaded')

        for stage_index, stage in enumerate(plan['stages']):
            stage_tokens = 0
            charge = update_charge(stage['sequence_length'])
            first_lr = last_lr = None
            for _ in range(stage['updates']):
                budget.tick('training_update')
                x_np, y_np, mask_np, targets = sampler.next_update(stage_index, stage)
                next_charge = charged_compute + charge
                require(next_charge <= COMPUTE_CAP, 'compute accounting exceeded cap')
                require(actual_tokens + targets <= PREDICTION_CAP,
                        'actual prediction accounting exceeded cap')
                lr = learning_rate(next_charge)
                if first_lr is None:
                    first_lr = lr
                last_lr = lr
                optimizer.zero_grad(set_to_none=True)
                for group in optimizer.param_groups:
                    group['lr'] = lr
                for begin in range(0, SEQUENCES, MICROBATCH):
                    budget.tick('training_microbatch')
                    x = torch.from_numpy(x_np[begin:begin + MICROBATCH]).to('cuda')
                    y = torch.from_numpy(y_np[begin:begin + MICROBATCH]).to('cuda')
                    mask = torch.from_numpy(mask_np[begin:begin + MICROBATCH]).to('cuda')
                    with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                        logits = model(input_ids=x, attention_mask=mask,
                                       use_cache=False, return_dict=True).logits
                    # The denominator is shared by all eight microbatches.
                    # FP32 CE is outside the BF16 forward autocast context.
                    with torch.autocast(device_type='cuda', enabled=False):
                        loss = torch.nn.functional.cross_entropy(
                            logits.float().reshape(-1, logits.shape[-1]),
                            y.reshape(-1), ignore_index=-100, reduction='sum') / targets
                    require(bool(torch.isfinite(loss).item()), 'nonfinite training loss')
                    loss.backward()
                    del loss, logits, x, y, mask
                budget.tick('before_optimizer_step')
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True, foreach=False)
                optimizer.step()
                torch.cuda.synchronize()
                updates += 1
                actual_tokens += targets
                stage_tokens += targets
                charged_compute = next_charge
                budget.tick('optimizer_update_completed')
            records.append({
                'stage': stage_index + 1,
                'updates': stage['updates'],
                'sequence_length': stage['sequence_length'],
                'packing': stage['packing'],
                'actual_tokens': stage_tokens,
                'charged_compute': stage['updates'] * charge,
                'first_learning_rate': first_lr,
                'last_learning_rate': last_lr,
            })
        require(updates == sum(stage['updates'] for stage in plan['stages']),
                'completed update accounting')
        require(charged_compute == sum(record['charged_compute'] for record in records),
                'completed compute accounting')
        require(actual_tokens == sum(record['actual_tokens'] for record in records),
                'completed prediction accounting')
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        budget.tick('training_completed')
    finally:
        optimizer = None
        if train is not None:
            train.close()
        gc.collect()

    budget.tick('training_return')
    receipt = {
        'status': 'completed',
        'updates': updates,
        'actual_tokens': actual_tokens,
        'charged_compute': charged_compute,
        'compute_units': 'declared_64_times_L_times_384_plus_L_proxy',
        'elapsed_seconds': time.monotonic() - budget.entry_mono,
        'submission_sha256': submission_hash,
        'train_manifest_sha256': train_manifest_sha256,
        'model_repository': MODEL_REPOSITORY,
        'model_revision': MODEL_REVISION,
        'model_files_sha256': model_hashes,
        'stages': records,
    }
    return model, receipt
