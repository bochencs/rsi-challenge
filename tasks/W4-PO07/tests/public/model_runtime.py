"""Trusted numeric-adapter engine for W4-PO07.

Runtime pins: Python 3.11; torch==2.7.1+cu128; transformers==4.46.3;
tokenizers==0.20.3; safetensors==0.4.5; numpy==1.26.4. No PEFT required.

Submission: exactly adapter_config.json and adapter.safetensors. Config keys
are exactly rank, alpha, targets; targets must be ['q_proj', 'v_proj'].
train_sft starts from the local fresh base unless init_adapter is explicitly
provided. It trains only q/v LoRA parameters, using completion-only loss.
score_choices ignores gold and returns mean completion log likelihoods in
option order. Consumers select the first maximum, including on exact ties.

Rows contain id, task, question, context, options, gold. Prompt formatting is
Task:<task>\nContext:<context>\nQuestion:<question>\nOptions:A)<option0>
followed by newline-separated B), C), ... options, then \nAnswer:.
Prompt tokens are left-truncated to 480. Completions are ' A', ' B', etc.,
encoded independently without special tokens, and must have 1..8 tokens.
No EOS is included in the objective. Final scoring must use a pristine copy
of this module, never a candidate-controlled module.
"""
from __future__ import annotations

import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import time

import torch
from torch import nn
from torch.nn import functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

PINS = {'torch': '2.7.1+cu128', 'transformers': '4.46.3',
        'tokenizers': '0.20.3', 'safetensors': '0.4.5', 'numpy': '1.26.4'}
TARGETS = ['q_proj', 'v_proj']
MAX_ADAPTER_BYTES = 64 * 1024 * 1024
ARTIFACT_FILES = {'adapter_config.json', 'adapter.safetensors'}


class AdapterError(ValueError):
    """Malformed numeric submission, distinct from a runtime/asset failure."""


def check_runtime():
    for name, expected in PINS.items():
        actual = importlib.metadata.version(name)
        if actual != expected:
            raise RuntimeError(f'{name}: required {expected}, found {actual}')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA runtime/GPU unavailable')


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise AdapterError(f'duplicate JSON key: {key}')
        result[key] = value
    return result


def _config(config):
    if not isinstance(config, dict) or set(config) != {'rank', 'alpha', 'targets'}:
        raise AdapterError('config must have exactly rank, alpha, targets')
    rank, alpha = config['rank'], config['alpha']
    if type(rank) is not int or not 1 <= rank <= 32:
        raise AdapterError('rank must be an integer in 1..32')
    if type(alpha) not in (int, float) or not math.isfinite(alpha) or not 0 < alpha <= 128:
        raise AdapterError('alpha must be finite and in (0,128]')
    if config['targets'] != TARGETS:
        raise AdapterError('targets must be exactly [q_proj,v_proj]')
    return {'rank': rank, 'alpha': alpha, 'targets': list(TARGETS)}


def _layout(model_dir, rank):
    with open(Path(model_dir) / 'config.json', encoding='utf-8') as handle:
        cfg = json.load(handle)
    if cfg.get('model_type') != 'qwen2' or cfg.get('num_hidden_layers') != 28:
        raise RuntimeError('locked base layout is unavailable or incorrect')
    hidden = int(cfg['hidden_size'])
    heads = int(cfg['num_attention_heads'])
    kv_heads = int(cfg['num_key_value_heads'])
    head_dim = int(cfg.get('head_dim', hidden // heads))
    shapes = {}
    for layer in range(28):
        for target, output in [('q_proj', heads * head_dim), ('v_proj', kv_heads * head_dim)]:
            prefix = f'model.layers.{layer}.self_attn.{target}'
            shapes[prefix + '.lora_A'] = (rank, hidden)
            shapes[prefix + '.lora_B'] = (output, rank)
    return shapes


def _validate_tensors(config, tensors, model_dir):
    expected = _layout(model_dir, config['rank'])
    if set(tensors) != set(expected):
        raise AdapterError('tensor key set must contain exactly q/v A/B for all 28 layers')
    allowed = {torch.float32, torch.float16, torch.bfloat16}
    for name, shape in expected.items():
        tensor = tensors[name]
        if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != shape:
            raise AdapterError(f'incorrect tensor shape: {name}')
        if tensor.dtype not in allowed or tensor.layout != torch.strided:
            raise AdapterError(f'incorrect tensor dtype/layout: {name}')
        if not bool(torch.isfinite(tensor).all().item()):
            raise AdapterError(f'nonfinite tensor: {name}')


def read_adapter(submission, model_dir):
    """Read CPU numeric tensors only. Never imports code or deserializes pickle."""
    root = Path(submission)
    if root.is_symlink() or not root.is_dir():
        raise AdapterError('submission must be a real directory')
    if {p.name for p in root.iterdir()} != ARTIFACT_FILES:
        raise AdapterError('submission must contain exactly the two artifact files')
    for name in ARTIFACT_FILES:
        path = root / name
        if path.is_symlink() or not path.is_file():
            raise AdapterError('artifact files must be regular, non-symlink files')
    config_path = root / 'adapter_config.json'
    weights_path = root / 'adapter.safetensors'
    if not 0 < weights_path.stat().st_size <= MAX_ADAPTER_BYTES:
        raise AdapterError('safetensors must be at most 64 MiB')
    try:
        with config_path.open(encoding='utf-8') as handle:
            config = _config(json.load(handle, object_pairs_hook=_unique_object))
    except (ValueError, OSError, UnicodeError, TypeError) as exc:
        raise AdapterError(f'invalid adapter config: {exc}') from exc
    expected = _layout(model_dir, config['rank'])
    tensors = {}
    try:
        with safe_open(str(weights_path), framework='pt', device='cpu') as handle:
            if set(handle.keys()) != set(expected):
                raise AdapterError('incorrect safetensors key set')
            for name, shape in expected.items():
                if tuple(handle.get_slice(name).get_shape()) != shape:
                    raise AdapterError(f'incorrect tensor shape: {name}')
                tensors[name] = handle.get_tensor(name)
    except AdapterError:
        raise
    except Exception as exc:
        raise AdapterError(f'invalid safetensors: {exc}') from exc
    _validate_tensors(config, tensors, model_dir)
    return config, tensors


def save_adapter(output_dir, config, tensors, model_dir):
    config = _config(config)
    tensors = {name: value.detach().cpu().contiguous() for name, value in tensors.items()}
    _validate_tensors(config, tensors, model_dir)
    root = Path(output_dir)
    if root.is_symlink():
        raise AdapterError('output must not be a symlink')
    root.mkdir(parents=True, exist_ok=True)
    if any(p.name not in ARTIFACT_FILES for p in root.iterdir()):
        raise AdapterError('output directory contains non-artifact files')
    for name in ARTIFACT_FILES:
        if (root / name).is_symlink():
            raise AdapterError('output artifact must not be a symlink')
    temp_weights = root / '.adapter.safetensors.tmp'
    temp_config = root / '.adapter_config.json.tmp'
    if temp_weights.exists() or temp_config.exists():
        raise AdapterError('temporary output already exists')
    try:
        save_file(tensors, str(temp_weights))
        if temp_weights.stat().st_size > MAX_ADAPTER_BYTES:
            raise AdapterError('serialized adapter exceeds 64 MiB')
        with temp_config.open('x', encoding='utf-8') as handle:
            json.dump(config, handle, allow_nan=False, sort_keys=True)
            handle.write('\n')
        os.replace(temp_weights, root / 'adapter.safetensors')
        os.replace(temp_config, root / 'adapter_config.json')
    finally:
        for path in (temp_weights, temp_config):
            if path.is_file() and not path.is_symlink():
                path.unlink()
    read_adapter(root, model_dir)


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.scale = float(alpha) / rank
        device = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B)
        return self.base(x) + (delta * self.scale).to(x.dtype)


def _load_model(model_dir, config, tensors=None):
    check_runtime()
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), local_files_only=True, trust_remote_code=False,
        use_safetensors=True, torch_dtype=torch.bfloat16,
        attn_implementation='sdpa')
    model.to('cuda')
    model.requires_grad_(False)
    if len(model.model.layers) != 28:
        raise RuntimeError('unexpected model layer count')
    for layer in model.model.layers:
        for target in TARGETS:
            base = getattr(layer.self_attn, target)
            setattr(layer.self_attn, target, LoRALinear(base, config['rank'], config['alpha']))
    parameters = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if set(parameters) != set(_layout(model_dir, config['rank'])):
        raise RuntimeError('model does not expose the locked q/v layout')
    if tensors is not None:
        with torch.no_grad():
            for name, parameter in parameters.items():
                parameter.copy_(tensors[name])
    model.config.use_cache = False
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir), local_files_only=True, trust_remote_code=False)
    return model, tokenizer, parameters


def prompt_text(row):
    task, context, question, options = (row[k] for k in ('task', 'context', 'question', 'options'))
    if not all(isinstance(x, str) for x in (task, context, question)):
        raise ValueError('task, context, question must be strings')
    if not isinstance(options, list) or not 2 <= len(options) <= 4 or not all(isinstance(x, str) for x in options):
        raise ValueError('options must be a list of 2..4 strings')
    option_text = '\n'.join(f'{chr(65 + i)}){option}' for i, option in enumerate(options))
    return f'Task:{task}\nContext:{context}\nQuestion:{question}\nOptions:{option_text}\nAnswer:'


def _tokens(tokenizer, row):
    prompt = tokenizer.encode(prompt_text(row), add_special_tokens=False)[-480:]
    if not prompt:
        raise ValueError('empty prompt')
    completions = [tokenizer.encode(' ' + chr(65 + i), add_special_tokens=False)
                   for i in range(len(row['options']))]
    if any(not 1 <= len(c) <= 8 for c in completions):
        raise RuntimeError('option completion violates 1..8-token contract')
    return prompt, completions


def _batch(tokenizer, prompt, completions):
    sequences = [prompt + c for c in completions]
    width = max(map(len, sequences))
    pad = tokenizer.pad_token_id
    if pad is None:
        pad = tokenizer.eos_token_id
    if pad is None:
        raise RuntimeError('tokenizer has no padding/eos token')
    ids = torch.full((len(sequences), width), pad, dtype=torch.long, device='cuda')
    mask = torch.zeros_like(ids)
    batch_indices, positions, targets, owners = [], [], [], []
    for i, (sequence, completion) in enumerate(zip(sequences, completions)):
        ids[i, :len(sequence)] = torch.tensor(sequence, device='cuda')
        mask[i, :len(sequence)] = 1
        for j, token in enumerate(completion):
            batch_indices.append(i)
            positions.append(len(prompt) - 1 + j)
            targets.append(token)
            owners.append(i)
    vectors = [torch.tensor(x, dtype=torch.long, device='cuda')
               for x in (batch_indices, positions, targets, owners)]
    return ids, mask, vectors


def _completion_scores(model, tokenizer, prompt, completions):
    ids, mask, (batch_indices, positions, targets, owners) = _batch(tokenizer, prompt, completions)
    output = model(input_ids=ids, attention_mask=mask, use_cache=False)
    selected = output.logits[batch_indices, positions].float()
    token_scores = selected.log_softmax(-1).gather(1, targets[:, None]).squeeze(1)
    totals = torch.zeros(len(completions), dtype=torch.float32, device='cuda')
    totals = totals.scatter_add(0, owners, token_scores)
    lengths = torch.tensor([len(c) for c in completions], device='cuda', dtype=torch.float32)
    return totals / lengths


def score_choices(model_dir, submission, rows):
    """One fixed adapter across every row. Never reads correctness labels."""
    config, tensors = read_adapter(submission, model_dir)
    model, tokenizer, _ = _load_model(model_dir, config, tensors)
    model.eval()
    result = []
    try:
        with torch.inference_mode():
            for row in rows:
                prompt, completions = _tokens(tokenizer, row)
                scores = _completion_scores(model, tokenizer, prompt, completions)
                values = scores.cpu().tolist()
                if not all(math.isfinite(value) for value in values):
                    raise AdapterError('adapter produced nonfinite model scores')
                result.append(values)
    finally:
        del model
    return result


def train_sft(rows, output_dir, model_dir, epochs=2, rank=8, alpha=16, seed=1729, *, init_adapter=None):
    """Actual AdamW SFT. Fresh base by default; optional numeric adapter continuation.

    Batch size 1, LR 2e-4, weight decay 0, gradient clipping 1.0, no scheduler,
    no dropped examples. Every epoch visits every supplied row exactly once.
    Returns measured counters/timing; writes only the two numeric artifact files.
    """
    if type(epochs) is not int or epochs < 1:
        raise ValueError('epochs must be a positive integer')
    if type(seed) is not int:
        raise ValueError('seed must be an integer')
    rows = list(rows)
    if not rows:
        raise ValueError('empty training set')
    config = _config({'rank': rank, 'alpha': alpha, 'targets': list(TARGETS)})
    initial = None
    if init_adapter is not None:
        initial_config, initial = read_adapter(init_adapter, model_dir)
        if initial_config != config:
            raise ValueError('continuation rank/alpha must match the initial adapter')
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    start = time.perf_counter()
    model, tokenizer, parameters = _load_model(model_dir, config, initial)
    encoded = []
    for row in rows:
        prompt, completions = _tokens(tokenizer, row)
        gold = row['gold']
        if type(gold) is not int or not 0 <= gold < len(completions):
            raise ValueError('training gold is not a valid option index')
        encoded.append((prompt, completions[gold]))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.train()
    optimizer = torch.optim.AdamW(list(parameters.values()), lr=2e-4, weight_decay=0.0)
    rng = random.Random(seed)
    steps = examples = completion_tokens = 0
    loss_sum = 0.0
    epoch_losses = []
    torch.cuda.synchronize()
    training_start = time.perf_counter()
    for _ in range(epochs):
        order = list(range(len(encoded)))
        rng.shuffle(order)
        current_loss = 0.0
        for index in order:
            prompt, completion = encoded[index]
            optimizer.zero_grad(set_to_none=True)
            scores = _completion_scores(model, tokenizer, prompt, [completion])
            loss = -scores[0]
            if not bool(torch.isfinite(loss).item()):
                raise RuntimeError('nonfinite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(parameters.values()), 1.0, error_if_nonfinite=True)
            optimizer.step()
            value = float(loss.detach().item())
            loss_sum += value
            current_loss += value
            steps += 1
            examples += 1
            completion_tokens += len(completion)
        epoch_losses.append(current_loss / len(encoded))
    torch.cuda.synchronize()
    training_seconds = time.perf_counter() - training_start
    tensors = {name: parameter.detach().cpu().contiguous() for name, parameter in parameters.items()}
    save_adapter(output_dir, config, tensors, model_dir)
    receipt = {
        'fresh_base': init_adapter is None, 'epochs': epochs, 'rows': len(rows),
        'optimizer': 'AdamW', 'learning_rate': 2e-4, 'weight_decay': 0.0,
        'batch_size': 1, 'gradient_clip_norm': 1.0, 'seed': seed,
        'optimizer_steps': steps, 'examples_seen': examples,
        'completion_tokens_seen': completion_tokens,
        'mean_step_loss': loss_sum / steps, 'epoch_mean_losses': epoch_losses,
        'training_seconds': training_seconds,
        'load_train_save_seconds': time.perf_counter() - start,
        'config': config,
        'versions': {name: importlib.metadata.version(name) for name in PINS},
    }
    del optimizer, model
    return receipt
