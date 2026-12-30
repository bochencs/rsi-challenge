"""Trusted/public numerical engine for W4-PO04.

Host-provisioned dependencies (no installation or network access here):
Python 3.11, torch==2.7.1+cu128, transformers==4.46.3,
tokenizers==0.20.3, safetensors==0.4.5, numpy==1.26.4.

Public data under /task/data:
  train.jsonl: id, question, chosen, rejected, group, noise_probability (512)
  calibration.jsonl and dev.jsonl: id, question, correct, incorrect, group (64 each)
The noisy training file has no correctness flag or original explanation.
Groups have noise probabilities [0.10, 0.20, 0.30, 0.40].

Submission: exactly adapter.safetensors and adapter_config.json. Config keys
are exactly rank, alpha, targets; rank is an integer 1..32, alpha is finite
and in (0,128], and targets is ["q_proj", "v_proj"]. All 112 q/v LoRA A/B
parameters, and no other tensors, must be supplied for the locked 28 layers.
The safetensors file must be at most 64 MiB. No candidate code is loaded.

Scoring uses the literal prompt 'Question: {question}\nAnswer:', tokenized
separately from each completion without special tokens. Prompt tokens are
left-truncated to 480; completions must have 1..32 tokens and are not truncated.
Only completion tokens contribute. score_pairs returns completion MEAN log
likelihoods, in (correct, incorrect) order. The separately owned evaluator
applies the 1e-8 tie rule and group-macro accuracy, not this module.
Public evaluation: python /task/public/evaluate.py --submission /submission
--suite dev --output /tmp/dev.json. The evaluator is provided by the verifier.

train_dpo starts from the locked fresh base, uses completion SUM log likelihoods
for DPO, and does not continue an existing adapter. It performs two epochs by
default, minibatch four pairs, effective batch sixteen, AdamW lr=2e-4,
beta=0.1, with the declared group noise probabilities as label smoothing.
Calibration pairs have zero label smoothing. Frozen-base reference log
likelihoods are actually computed before attaching trainable modules.
There is no training, model loading, or GPU allocation at import time.
"""

import hashlib
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer


DEPENDENCIES = {
    'torch': '2.7.1+cu128', 'transformers': '4.46.3',
    'tokenizers': '0.20.3', 'safetensors': '0.4.5', 'numpy': '1.26.4',
}
MODEL_REPOSITORY = 'Qwen/Qwen2.5-Math-1.5B'
MODEL_REVISION = '4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2'
MODEL_FILES = {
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
TARGETS = ['q_proj', 'v_proj']
NOISE = (0.10, 0.20, 0.30, 0.40)
MAX_ADAPTER_BYTES = 64 * 1024 * 1024


class ArtifactError(ValueError):
    """Malformed candidate artifact, not an infrastructure failure."""


class DataError(ValueError):
    """Input rows violate the public data/tokenization contract."""


class InfrastructureError(RuntimeError):
    """Missing or invalid locked assets, or unavailable required runtime."""


def _no_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate JSON key: ' + key)
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError('non-finite JSON number: ' + value)


def _json_loads(text):
    return json.loads(text, object_pairs_hook=_no_duplicate_keys,
                      parse_constant=_reject_constant)


def _validate_config(config):
    if not isinstance(config, dict) or set(config) != {'rank', 'alpha', 'targets'}:
        raise ArtifactError('config must have exactly rank, alpha, targets')
    rank, alpha = config['rank'], config['alpha']
    if type(rank) is not int or not 1 <= rank <= 32:
        raise ArtifactError('rank must be an integer in 1..32')
    if type(alpha) not in (int, float):
        raise ArtifactError('alpha must be numeric, not Boolean')
    try:
        valid_alpha = math.isfinite(alpha) and 0 < alpha <= 128
    except (ValueError, OverflowError):
        valid_alpha = False
    if not valid_alpha:
        raise ArtifactError('alpha must be finite and in (0,128]')
    if config['targets'] != TARGETS:
        raise ArtifactError('targets must be [q_proj, v_proj] in that order')
    return config


def _shapes(rank):
    # Dimensions of the content-locked Qwen2.5-Math-1.5B, including GQA v_proj.
    result = {}
    for layer in range(28):
        for target, out_features in (('q_proj', 1536), ('v_proj', 256)):
            prefix = f'model.layers.{layer}.self_attn.{target}.'
            result[prefix + 'lora_A'] = (rank, 1536)
            result[prefix + 'lora_B'] = (out_features, rank)
    return result


def validate_adapter(submission, model=None):
    """Strict data-only validation; returns (config, CPU tensor dictionary).

    Optional model checks the locked module dimensions too. This helper never
    executes submission files and never uses pickle or torch.load.
    """
    root = Path(submission)
    try:
        if root.is_symlink() or not root.is_dir():
            raise ArtifactError('submission must be a regular directory')
        entries = list(root.iterdir())
        if {p.name for p in entries} != {'adapter.safetensors', 'adapter_config.json'}:
            raise ArtifactError('submission must contain exactly the two adapter files')
        if any(p.is_symlink() or not p.is_file() for p in entries):
            raise ArtifactError('adapter files must be regular files, not symlinks')
        config_path = root / 'adapter_config.json'
        if not 0 < config_path.stat().st_size <= 4096:
            raise ArtifactError('invalid config size')
        config = _validate_config(_json_loads(config_path.read_text(encoding='utf-8')))
        tensor_path = root / 'adapter.safetensors'
        if not 0 < tensor_path.stat().st_size <= MAX_ADAPTER_BYTES:
            raise ArtifactError('safetensors file exceeds 64 MiB or is empty')
        tensors = load_file(str(tensor_path), device='cpu')
        shapes = _shapes(config['rank'])
        if set(tensors) != set(shapes):
            raise ArtifactError('tensor keys do not exactly match all 28 layers of q/v A/B')
        for name, expected in shapes.items():
            tensor = tensors[name]
            if tuple(tensor.shape) != expected:
                raise ArtifactError('incorrect shape for ' + name)
            if tensor.dtype not in (torch.float32, torch.float16, torch.bfloat16):
                raise ArtifactError('unsupported tensor dtype for ' + name)
            if not bool(torch.isfinite(tensor).all().item()):
                raise ArtifactError('non-finite tensor: ' + name)
        if model is not None:
            _check_model_dimensions(model)
        return config, tensors
    except ArtifactError:
        raise
    except Exception as exc:
        raise ArtifactError('cannot parse adapter: ' + str(exc)) from exc


def verify_model_lock(model_dir):
    """Hash supplied local bytes; return their actual inventory, never a receipt."""
    root = Path(model_dir)
    inventory = {}
    for name, (size, digest) in MODEL_FILES.items():
        path = root / name
        try:
            if not path.is_file() or path.stat().st_size != size:
                raise InfrastructureError('missing/wrong-sized locked model file: ' + name)
            hasher = hashlib.sha256()
            actual_size = 0
            with path.open('rb') as stream:
                for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                    hasher.update(chunk)
                    actual_size += len(chunk)
            actual_hash = hasher.hexdigest()
            if actual_size != size or actual_hash != digest:
                raise InfrastructureError('model content lock mismatch: ' + name)
            inventory[name] = {'bytes': actual_size, 'sha256': actual_hash}
        except OSError as exc:
            raise InfrastructureError('cannot read locked model file: ' + name) from exc
    return inventory


def _check_model_dimensions(model):
    if model.config.num_hidden_layers != 28 or model.config.hidden_size != 1536:
        raise InfrastructureError('unexpected locked model architecture')
    for layer in range(28):
        for target, out_features in (('q_proj', 1536), ('v_proj', 256)):
            module = model.get_submodule(f'model.layers.{layer}.self_attn.{target}')
            if module.in_features != 1536 or module.out_features != out_features:
                raise InfrastructureError('unexpected q/v projection dimensions')


def _load_locked_model(model_dir):
    inventory = verify_model_lock(model_dir)
    if not torch.cuda.is_available():
        raise InfrastructureError('the required CUDA GPU is unavailable')
    torch.set_num_threads(8)
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            str(model_dir), local_files_only=True, trust_remote_code=False)
        model, loading = AutoModelForCausalLM.from_pretrained(
            str(model_dir), local_files_only=True, trust_remote_code=False,
            use_safetensors=True, torch_dtype=torch.bfloat16,
            attn_implementation='sdpa', output_loading_info=True)
        if any(loading.get(key) for key in
               ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
            raise InfrastructureError('locked checkpoint did not load exactly: ' + str(loading))
        _check_model_dimensions(model)
        model.requires_grad_(False)
        model.config.use_cache = False
        model.to('cuda')
        model.eval()
        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is None:
            raise InfrastructureError('locked tokenizer has no padding or EOS token')
        return model, tokenizer, inventory
    except InfrastructureError:
        raise
    except Exception as exc:
        raise InfrastructureError('locked model/runtime initialization failed: ' + str(exc)) from exc


class LoRALinear(nn.Module):
    """Frozen linear plus FP32 A/B parameters; no peft dependency."""

    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.scale = float(alpha) / rank
        self.lora_A = nn.Parameter(torch.empty(
            rank, base.in_features, dtype=torch.float32, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(
            base.out_features, rank, dtype=torch.float32, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.base.requires_grad_(False)

    def forward(self, x):
        ordinary = self.base(x)
        update = F.linear(F.linear(x.float(), self.lora_A), self.lora_B)
        return ordinary + (update * self.scale).to(ordinary.dtype)


def install_lora(model, rank=8, alpha=16, tensors=None):
    """Freeze the base and install both projections in every layer."""
    config = _validate_config({'rank': rank, 'alpha': alpha, 'targets': list(TARGETS)})
    _check_model_dimensions(model)
    model.requires_grad_(False)
    for layer in range(28):
        attention = model.get_submodule(f'model.layers.{layer}.self_attn')
        for target in TARGETS:
            base = getattr(attention, target)
            if isinstance(base, LoRALinear):
                raise ValueError('LoRA is already installed')
            wrapped = LoRALinear(base, config['rank'], config['alpha'])
            if tensors is not None:
                prefix = f'model.layers.{layer}.self_attn.{target}.'
                with torch.no_grad():
                    wrapped.lora_A.copy_(tensors[prefix + 'lora_A'])
                    wrapped.lora_B.copy_(tensors[prefix + 'lora_B'])
            setattr(attention, target, wrapped)
    parameters = {name: param for name, param in model.named_parameters() if param.requires_grad}
    if set(parameters) != set(_shapes(rank)):
        raise InfrastructureError('trainable parameter boundary is not exactly the LoRA tensors')
    return list(parameters.values())


def save_adapter(model, output_dir, rank, alpha):
    """Export all learned numeric parameters; no base weights or optimizer cache."""
    config = _validate_config({'rank': rank, 'alpha': alpha, 'targets': list(TARGETS)})
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    allowed = {'adapter.safetensors', 'adapter_config.json'}
    if root.is_symlink() or any(p.name not in allowed or p.is_symlink() or not p.is_file()
                                for p in root.iterdir()):
        raise ArtifactError('output directory must be empty or contain only regular adapter files')
    named = dict(model.named_parameters())
    tensors = {name: named[name].detach().to(device='cpu', dtype=torch.float32).contiguous()
               for name in _shapes(rank)}
    if any(not bool(torch.isfinite(tensor).all().item()) for tensor in tensors.values()):
        raise ArtifactError('training produced non-finite parameters')
    # These two temporary files are owned by this export operation only.
    tensor_tmp = root / '.adapter.safetensors.tmp'
    config_tmp = root / '.adapter_config.json.tmp'
    for path in (tensor_tmp, config_tmp):
        if path.exists() or path.is_symlink():
            raise ArtifactError('refusing to overwrite a preexisting export temporary file')
    save_file(tensors, str(tensor_tmp))
    config_tmp.write_text(json.dumps(config, sort_keys=True) + '\n', encoding='utf-8')
    os.replace(tensor_tmp, root / 'adapter.safetensors')
    os.replace(config_tmp, root / 'adapter_config.json')
    validate_adapter(root)


def _encode(tokenizer, question, completion):
    if not isinstance(question, str) or not question.strip():
        raise DataError('question must be a nonempty string')
    if not isinstance(completion, str) or not completion:
        raise DataError('completion must be a nonempty string')
    prompt = tokenizer.encode('Question: ' + question + '\nAnswer:', add_special_tokens=False)[-480:]
    answer = tokenizer.encode(completion, add_special_tokens=False)
    if not prompt or not 1 <= len(answer) <= 32:
        raise DataError('invalid prompt or completion token count')
    return prompt, answer


def _sequence_values(model, tokenizer, sequences):
    """Differentiable (sumLL, meanLL), with prompt and padding excluded."""
    encoded = [_encode(tokenizer, question, answer) for question, answer in sequences]
    if not encoded:
        raise DataError('empty model batch')
    width = max(len(prompt) + len(answer) for prompt, answer in encoded)
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    device = next(model.parameters()).device
    ids = torch.full((len(encoded), width), pad_id, dtype=torch.long, device=device)
    attention = torch.zeros_like(ids)
    completion_mask = torch.zeros_like(ids, dtype=torch.bool)
    for i, (prompt, answer) in enumerate(encoded):
        length = len(prompt) + len(answer)
        ids[i, :length] = torch.tensor(prompt + answer, dtype=torch.long, device=device)
        attention[i, :length] = 1
        completion_mask[i, len(prompt):length] = True
    outputs = model(input_ids=ids, attention_mask=attention, use_cache=False, return_dict=True)
    # Position t predicts token t+1; select only actual completion targets BEFORE
    # the FP32 log-softmax, avoiding a full-vocabulary FP32 copy at prompt positions.
    mask = completion_mask[:, 1:]
    positions = mask.nonzero(as_tuple=False)
    selected_logits = outputs.logits[:, :-1, :][mask].float()
    targets = ids[:, 1:][mask]
    values = F.log_softmax(selected_logits, dim=-1).gather(1, targets[:, None]).squeeze(1)
    sums = torch.zeros(len(encoded), device=device, dtype=torch.float32).index_add(
        0, positions[:, 0], values)
    counts = mask.sum(dim=1).to(torch.float32)
    return sums, sums / counts


def _pair_values(model, tokenizer, rows, first_key, second_key, mean=False):
    sequences = []
    for row in rows:
        if not isinstance(row, dict) or any(key not in row for key in
                                            ('question', first_key, second_key)):
            raise DataError('missing question or completion field')
        sequences.extend([(row['question'], row[first_key]), (row['question'], row[second_key])])
    sums, means = _sequence_values(model, tokenizer, sequences)
    return (means if mean else sums).reshape(len(rows), 2)


def score_pairs(model_dir, submission, rows):
    """Use the independent canonical FP32 completion-likelihood implementation."""
    from scoring import score_pairs as canonical_score_pairs
    return canonical_score_pairs(model_dir, submission, rows)


def _read_training_rows(path, clean):
    try:
        with Path(path).open(encoding='utf-8') as stream:
            rows = [_json_loads(line) for line in stream if line.strip()]
    except (OSError, ValueError) as exc:
        raise DataError('cannot read training/calibration JSONL: ' + str(exc)) from exc
    expected_count = 64 if clean else 512
    expected_keys = ({'id', 'question', 'correct', 'incorrect', 'group'} if clean else
                     {'id', 'question', 'chosen', 'rejected', 'group', 'noise_probability'})
    if len(rows) != expected_count:
        raise DataError(f'expected exactly {expected_count} rows in {path}')
    groups = [0, 0, 0, 0]
    seen = set()
    normalized = []
    for row in rows:
        if not isinstance(row, dict) or set(row) != expected_keys:
            raise DataError('training/calibration row schema mismatch')
        group = row['group']
        if type(group) is not int or not 0 <= group < 4:
            raise DataError('invalid group')
        if not isinstance(row['id'], str) or row['id'] in seen:
            raise DataError('invalid or duplicate ID')
        seen.add(row['id'])
        groups[group] += 1
        first, second = ('correct', 'incorrect') if clean else ('chosen', 'rejected')
        if any(not isinstance(row[key], str) or not row[key] for key in
               ('question', first, second)):
            raise DataError('question and options must be nonempty strings')
        if row[first] == row[second]:
            raise DataError('pair options must differ')
        epsilon = 0.0 if clean else row['noise_probability']
        if not clean:
            if type(epsilon) not in (int, float) or not math.isfinite(epsilon):
                raise DataError('invalid noise probability')
            if abs(epsilon - NOISE[group]) > 1e-12:
                raise DataError('noise probability does not match group')
        normalized.append({'id': row['id'], 'question': row['question'],
                           'chosen': row[first], 'rejected': row[second],
                           'epsilon': float(epsilon)})
    if groups != [expected_count // 4] * 4:
        raise DataError('training/calibration groups must be balanced')
    return normalized


def train_dpo(train_path, calibration_path, output_dir, model_dir,
              epochs=2, rank=8, alpha=16, seed=1729):
    """Actual conservative DPO baseline; returns measured training summaries only.

    No author-only labels or hidden data are read. The only clean supervision
    comes from the supplied public calibration file.
    """
    _validate_config({'rank': rank, 'alpha': alpha, 'targets': list(TARGETS)})
    if type(epochs) is not int or epochs < 1 or type(seed) is not int:
        raise ValueError('epochs must be positive and seed must be an integer')
    noisy = _read_training_rows(train_path, clean=False)
    calibration = _read_training_rows(calibration_path, clean=True)
    if {row['id'] for row in noisy} & {row['id'] for row in calibration}:
        raise DataError('training and calibration IDs overlap')
    rows = noisy + calibration
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model, tokenizer, inventory = _load_locked_model(model_dir)
    # Compute actual reference SUM log likelihoods using the frozen base with
    # no LoRA installed. Retain only these 576 numeric reference pairs in memory.
    references = torch.empty((len(rows), 2), dtype=torch.float32, device='cuda')
    with torch.inference_mode():
        for start in range(0, len(rows), 4):
            references[start:start + 4].copy_(_pair_values(
                model, tokenizer, rows[start:start + 4], 'chosen', 'rejected'))
    if not bool(torch.isfinite(references).all().item()):
        raise InfrastructureError('non-finite locked-base reference likelihoods')
    parameters = install_lora(model, rank, alpha)
    optimizer = torch.optim.AdamW(parameters, lr=2e-4, betas=(0.9, 0.999),
                                  eps=1e-8, weight_decay=0.0)
    generator = torch.Generator(device='cpu').manual_seed(seed)
    minibatch, accumulation, beta = 4, 4, 0.1
    summaries = []
    optimizer_steps = 0
    # 576 rows divide exactly into effective batches of 16, so every update has
    # identical normalization, including at epoch boundaries.
    if len(rows) % (minibatch * accumulation):
        raise DataError('baseline requires complete effective batches')
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(rows), generator=generator).tolist()
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        for batch_index, start in enumerate(range(0, len(rows), minibatch)):
            indices = order[start:start + minibatch]
            batch = [rows[index] for index in indices]
            policy = _pair_values(model, tokenizer, batch, 'chosen', 'rejected')
            reference = references[indices]
            delta = (policy[:, 0] - policy[:, 1]) - (reference[:, 0] - reference[:, 1])
            z = beta * delta
            epsilon = torch.tensor([row['epsilon'] for row in batch],
                                   device=z.device, dtype=z.dtype)
            loss = (-(1.0 - epsilon) * F.logsigmoid(z) - epsilon * F.logsigmoid(-z)).mean()
            if not bool(torch.isfinite(loss).item()):
                raise RuntimeError('non-finite training loss')
            (loss / accumulation).backward()
            total_loss += float(loss.detach().item()) * len(batch)
            if (batch_index + 1) % accumulation == 0:
                torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.0, error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_steps += 1
        summary = {'epoch': epoch + 1, 'mean_training_loss': total_loss / len(rows),
                   'optimizer_steps': optimizer_steps, 'rows': len(rows)}
        summaries.append(summary)
        print(json.dumps(summary, sort_keys=True), flush=True)
    model.eval()
    save_adapter(model, output_dir, rank, alpha)
    return {'epochs': summaries, 'optimizer_steps': optimizer_steps,
            'rank': rank, 'alpha': alpha, 'seed': seed,
            'reference': 'fresh locked base; completion sum log likelihood',
            'model_inventory': inventory}
