"""Trusted, offline W4-PO02 training and generation engine.

Dependencies supplied by the host: Python 3.11, torch 2.7.1+cu128,
transformers 4.46.3, tokenizers 0.20.3, safetensors 0.4.5, numpy 1.26.4.
No training, model loading, or network access occurs at import.

Public interface:
  load_schedule(path, train_path) -> validated list[str]
  train_curriculum(model_dir, train_path, order, seed, output_dir=None)
      -> (model, tokenizer, evidence)
  generate_answers(model, tokenizer, prompts, batch_size=8,
                   max_new_tokens=256) -> list[str]

Prompts are exactly 'Question: {question}\\nAnswer:'. Training tokenizes the
concatenated prompt and original answer without automatic special tokens.
Tokens wholly within the prompt are masked. A boundary-straddling token is
a completion token. Right truncation keeps the first 511 tokens, followed
by exactly one explicitly appended EOS. EOS is supervised, padding is not.
Thus truncation never substitutes shortened source labels in the dataset.
The tokenizer must be fast to provide the boundary offsets.

All 28 layers receive q_proj/v_proj LoRA. A is independently Gaussian with
std=0.02 using a private CPU generator seeded by the suite seed; B is zero.
A/B and AdamW states are float32; frozen base forward is BF16. LoRA products
are evaluated in float32 and cast back to the base output dtype. No dropout,
merge, early stopping, scheduler, sampling, or checkpoint selection is used.
The evaluator, not this module, owns numeric extraction and scoring.
"""

import collections
import hashlib
import json
import math
import os
from pathlib import Path
import time

MODEL_LOCK = {
    'repo': 'Qwen/Qwen2.5-Math-1.5B',
    'revision': '4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2',
    'files': [
        {'file': 'config.json', 'sha256': '81d1dc3c9d4797466a24bfc140776894d15ac4ccce58a0220462b2106f2f4831', 'size_bytes': 676},
        {'file': 'generation_config.json', 'sha256': '8c970692323e3ea0e9b8b0a4dca79388d31226e41f83c9fd6014804280ebf6e8', 'size_bytes': 138},
        {'file': 'tokenizer_config.json', 'sha256': 'a668be4b083078aca7c38853dd929184e81534d72525a9c1ddb84ea6fd1de6f8', 'size_bytes': 7318},
        {'file': 'LICENSE', 'sha256': '832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e', 'size_bytes': 11343},
        {'file': 'README.md', 'sha256': '2fa98ea4581329d6c9e2d58d28be62484d68ff596f59bc9e4d1f20ff950a0b80', 'size_bytes': 3426},
        {'file': 'merges.txt', 'sha256': '599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3', 'size_bytes': 1671839},
        {'file': 'vocab.json', 'sha256': 'ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910', 'size_bytes': 2776833},
        {'file': 'tokenizer.json', 'sha256': 'c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539', 'size_bytes': 7031645},
        {'file': 'model.safetensors', 'sha256': 'f7aa8d665ab44d3b461bed742fe93cdcedc15d2e31e50dc372c126e6f720857b', 'size_bytes': 3087467144}
    ]
}
ADAPTER_CONFIG = {'rank': 8, 'alpha': 16, 'targets': ['q_proj', 'v_proj']}


class ArtifactError(ValueError):
    """Malformed schedule or numeric adapter; not a capability score."""


class InfrastructureError(RuntimeError):
    """Missing or incompatible trusted data, model, or runtime."""


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ArtifactError('Duplicate JSON key: ' + key)
        result[key] = value
    return result


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def verify_model(model_dir):
    root = Path(model_dir)
    for entry in MODEL_LOCK['files']:
        path = root / entry['file']
        if not path.is_file():
            raise InfrastructureError('Missing locked model file: ' + str(path))
        if path.stat().st_size != entry['size_bytes'] or _sha256(path) != entry['sha256']:
            raise InfrastructureError('Locked model content mismatch: ' + str(path))


def _read_train(train_path):
    rows = []
    with open(train_path, encoding='utf-8') as f:
        for line in f:
            row = json.loads(line)
            if set(row) != {'id', 'question', 'answer', 'difficulty'}:
                raise InfrastructureError('Unexpected public training schema')
            if not all(isinstance(row[k], str) for k in ('id', 'question', 'answer')):
                raise InfrastructureError('Non-string training field')
            if type(row['difficulty']) is not int or row['difficulty'] < 0:
                raise InfrastructureError('Invalid public difficulty')
            expected = hashlib.sha256(row['question'].strip().encode('utf-8')).hexdigest()
            if row['id'] != expected:
                raise InfrastructureError('Training source ID mismatch')
            rows.append(row)
    if len(rows) != 1024 or len({r['id'] for r in rows}) != 1024:
        raise InfrastructureError('Expected exactly 1024 distinct training rows')
    return rows


def validate_order(order, rows):
    if type(order) is not list or len(order) != 2048:
        raise ArtifactError('order must be a list of exactly 2048 source IDs')
    if not all(type(x) is str for x in order):
        raise ArtifactError('Every exposure must be a source ID string')
    counts = collections.Counter(order)
    expected = {r['id'] for r in rows}
    if set(counts) != expected or any(counts[x] != 2 for x in expected):
        raise ArtifactError('Each public training ID must occur exactly twice, with no other IDs')
    return list(order)


def load_schedule(path, train_path):
    path = Path(path)
    if path.stat().st_size > 1024 * 1024:
        raise ArtifactError('Schedule exceeds 1 MiB')
    try:
        value = json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=_unique_object)
    except (ValueError, UnicodeError) as exc:
        raise ArtifactError('Invalid schedule JSON') from exc
    if type(value) is not dict or set(value) != {'order'}:
        raise ArtifactError('Schedule must have exactly the key order')
    return validate_order(value['order'], _read_train(train_path))


def format_prompt(question):
    return 'Question: ' + question + '\nAnswer:'


def _install_lora(model, seed):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class LoRALinear(nn.Module):
        def __init__(self, base, generator):
            super().__init__()
            self.base = base
            initial = torch.randn((8, base.in_features), generator=generator, dtype=torch.float32) * 0.02
            self.A = nn.Parameter(initial.to(base.weight.device))
            self.B = nn.Parameter(torch.zeros((base.out_features, 8), device=base.weight.device, dtype=torch.float32))

        def forward(self, x):
            original = self.base(x)
            update = F.linear(F.linear(x.float(), self.A), self.B) * 2.0
            return original + update.to(original.dtype)

    if getattr(model.config, 'num_hidden_layers', None) != 28:
        raise InfrastructureError('Locked architecture must have 28 layers')
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    generator = torch.Generator(device='cpu').manual_seed(seed)
    modules = {}
    for i, layer in enumerate(model.model.layers):
        for target in ADAPTER_CONFIG['targets']:
            base = getattr(layer.self_attn, target)
            if not isinstance(base, nn.Linear):
                raise InfrastructureError('Unexpected attention projection type')
            wrapped = LoRALinear(base, generator)
            setattr(layer.self_attn, target, wrapped)
            modules[f'model.layers.{i}.self_attn.{target}'] = wrapped
    if len(modules) != 56:
        raise InfrastructureError('Expected 56 LoRA projections')
    model._curriculum_lora = modules
    return model


def _adapter_tensors(model):
    if not hasattr(model, '_curriculum_lora'):
        raise InfrastructureError('Model has no installed curriculum adapter')
    return {name + '.' + key: getattr(module, key)
            for name, module in model._curriculum_lora.items() for key in ('A', 'B')}


def save_adapter(model, output_dir):
    """Optional trusted export, never a replacement for the schedule artifact."""
    from safetensors.torch import save_file
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    tensors = {key: value.detach().float().cpu().contiguous()
               for key, value in _adapter_tensors(model).items()}
    save_file(tensors, str(root / 'adapter.safetensors'))
    (root / 'adapter_config.json').write_text(json.dumps(ADAPTER_CONFIG, sort_keys=True) + '\n', encoding='utf-8')


def load_adapter(model, adapter_dir):
    """Strict numeric-only reload into an already wrapped locked-base model."""
    import torch
    from safetensors.torch import load_file
    root = Path(adapter_dir)
    config = json.loads((root / 'adapter_config.json').read_text(encoding='utf-8'), object_pairs_hook=_unique_object)
    if type(config) is not dict or set(config) != set(ADAPTER_CONFIG):
        raise ArtifactError('Unexpected adapter configuration keys')
    if type(config['rank']) is not int or type(config['alpha']) is not int or config != ADAPTER_CONFIG:
        raise ArtifactError('Adapter configuration differs from the fixed recipe')
    expected = _adapter_tensors(model)
    path = root / 'adapter.safetensors'
    expected_bytes = sum(v.numel() * 4 for v in expected.values())
    if path.stat().st_size > expected_bytes + 1024 * 1024:
        raise ArtifactError('Oversized adapter')
    tensors = load_file(str(path), device='cpu')
    if set(tensors) != set(expected):
        raise ArtifactError('Unexpected adapter tensor keys')
    for key, value in tensors.items():
        if value.dtype != torch.float32 or value.shape != expected[key].shape or not torch.isfinite(value).all().item():
            raise ArtifactError('Invalid numeric adapter tensor: ' + key)
    with torch.no_grad():
        for key, value in tensors.items():
            expected[key].copy_(value.to(expected[key].device))
    return model


def _encode_training(tokenizer, row):
    prompt = format_prompt(row['question'])
    encoded = tokenizer(prompt + row['answer'], add_special_tokens=False, return_offsets_mapping=True)
    ids = list(encoded['input_ids'][:511])
    offsets = encoded['offset_mapping'][:511]
    labels = [token if end > len(prompt) else -100 for token, (_, end) in zip(ids, offsets)]
    ids.append(tokenizer.eos_token_id)
    labels.append(tokenizer.eos_token_id)
    if len(ids) < 2:
        raise InfrastructureError('Unexpected empty training text')
    return ids, labels


def train_curriculum(model_dir, train_path, order, seed, output_dir=None):
    """Always train fresh for all 2048 exposures and all 128 updates.

    order is the list in schedule.json, not an executable or a recipe.
    A schedule must be validated before any base loading or training.
    Optional output_dir exports numeric LoRA plus actual training evidence.
    The schedule digest below hashes canonical JSON, not the submission bytes;
    the evaluator must separately hash the actual submitted schedule file.
    """
    rows = _read_train(train_path)
    order = validate_order(order, rows)
    if type(seed) is not int or seed not in (1729, 2718):
        raise InfrastructureError('Suite seed must be 1729 (dev) or 2718 (final)')
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise InfrastructureError('A BF16-capable CUDA GPU is required')
    verify_model(model_dir)
    torch.set_num_threads(8)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    load_start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False, use_fast=True)
    if not tokenizer.is_fast or tokenizer.eos_token_id is None:
        raise InfrastructureError('Locked fast tokenizer with EOS is required')
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), local_files_only=True, trust_remote_code=False,
        use_safetensors=True, torch_dtype=torch.bfloat16, attn_implementation='sdpa'
    ).to('cuda:0')
    model = _install_lora(model, seed)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    model.train()
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - load_start
    encoded = {r['id']: _encode_training(tokenizer, r) for r in rows}
    parameters = [p for p in model.parameters() if p.requires_grad]
    if len(parameters) != 112 or any(p.dtype != torch.float32 for p in parameters):
        raise InfrastructureError('Unexpected LoRA parameter set')
    optimizer = torch.optim.AdamW(parameters, lr=2e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, foreach=False)
    token_total = 0
    losses = []
    consumed = collections.Counter()
    start = time.perf_counter()
    for update in range(128):
        group = order[update * 16:(update + 1) * 16]
        target_count = sum(sum(label != -100 for label in encoded[key][1][1:]) for key in group)
        if target_count <= 0:
            raise InfrastructureError('Empty effective-batch target set')
        optimizer.zero_grad(set_to_none=True)
        group_loss_sum = 0.0
        for offset in range(0, 16, 4):
            keys = group[offset:offset + 4]
            sequences = [encoded[key] for key in keys]
            length = max(len(ids) for ids, _ in sequences)
            input_ids = torch.full((len(keys), length), tokenizer.pad_token_id, dtype=torch.long, device='cuda:0')
            labels = torch.full_like(input_ids, -100)
            attention = torch.zeros_like(input_ids)
            for i, (ids, targets) in enumerate(sequences):
                input_ids[i, :len(ids)] = torch.tensor(ids, dtype=torch.long, device='cuda:0')
                labels[i, :len(ids)] = torch.tensor(targets, dtype=torch.long, device='cuda:0')
                attention[i, :len(ids)] = 1
            logits = model(input_ids=input_ids, attention_mask=attention, use_cache=False).logits
            loss_sum = F.cross_entropy(logits[:, :-1, :].float().reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1), ignore_index=-100, reduction='sum')
            (loss_sum / target_count).backward()
            group_loss_sum += float(loss_sum.detach().item())
            consumed.update(keys)
            del logits, loss_sum, input_ids, labels, attention
        norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        if not math.isfinite(float(norm.item())):
            raise InfrastructureError('Nonfinite training gradient')
        optimizer.step()
        losses.append(group_loss_sum / target_count)
        token_total += target_count
    torch.cuda.synchronize()
    train_seconds = time.perf_counter() - start
    if sum(consumed.values()) != 2048 or set(consumed.values()) != {2} or len(consumed) != 1024:
        raise InfrastructureError('Training exposure invariant failed')
    evidence = {
        'seed': seed,
        'fresh_base': True,
        'row_exposures': 2048,
        'unique_rows': 1024,
        'optimizer_updates': 128,
        'effective_batch_size': 16,
        'physical_batch_size': 4,
        'target_tokens': token_total,
        'exposures_by_id': dict(sorted(consumed.items())),
        'update_losses': losses,
        'model_load_seconds': load_seconds,
        'training_seconds': train_seconds,
        'canonical_schedule_sha256': hashlib.sha256(json.dumps({'order': order}, separators=(',', ':'), ensure_ascii=False).encode('utf-8')).hexdigest(),
        'model_revision': MODEL_LOCK['revision'],
        'adapter_config': dict(ADAPTER_CONFIG),
        'sequence_limit': 512,
        'truncation': 'first 511 concatenated-text tokens plus one EOS; prompt and padding masked',
        'lora_A_std': 0.02,
        'execution_scope': 'offline fresh-base training; no evaluation labels'
    }
    optimizer.zero_grad(set_to_none=True)
    del optimizer
    model.gradient_checkpointing_disable()
    model.disable_input_require_grads()
    model.config.use_cache = True
    model.eval()
    model._curriculum_training_evidence = evidence
    if output_dir is not None:
        save_adapter(model, output_dir)
        (Path(output_dir) / 'training_evidence.json').write_text(json.dumps(evidence, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return model, tokenizer, evidence


def generate_answers(model, tokenizer, prompts, batch_size=8, max_new_tokens=256):
    """Generate completion-only strings from already formatted prompt strings.

    Use format_prompt(question) to construct each prompt. No answer labels or
    curriculum IDs are accepted here. Actual generation timing is also made
    available as model._curriculum_generation_evidence; scoring is external.
    """
    import torch
    from transformers import GenerationConfig
    if batch_size != 8 or max_new_tokens != 256:
        raise InfrastructureError('Scoring requires batch_size=8 and max_new_tokens=256')
    if not isinstance(prompts, (list, tuple)) or not all(isinstance(x, str) for x in prompts):
        raise TypeError('prompts must be a sequence of prompt strings')
    model.eval()
    model.config.use_cache = True
    old_side = tokenizer.padding_side
    tokenizer.padding_side = 'left'
    config = GenerationConfig(
        do_sample=False, num_beams=1, max_new_tokens=256,
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id, use_cache=True,
        repetition_penalty=1.0, length_penalty=1.0
    )
    outputs = []
    torch.cuda.synchronize()
    start = time.perf_counter()
    try:
        with torch.inference_mode():
            for offset in range(0, len(prompts), 8):
                batch = tokenizer(list(prompts[offset:offset + 8]), add_special_tokens=False, padding=True, truncation=False, return_tensors='pt')
                batch = {key: value.to(next(model.parameters()).device) for key, value in batch.items()}
                width = batch['input_ids'].shape[1]
                generated = model.generate(**batch, generation_config=config)
                outputs.extend(tokenizer.batch_decode(generated[:, width:], skip_special_tokens=True, clean_up_tokenization_spaces=False))
        torch.cuda.synchronize()
        model._curriculum_generation_evidence = {
            'rows': len(outputs),
            'generation_seconds': time.perf_counter() - start,
            'batch_size': 8,
            'max_new_tokens': 256,
            'do_sample': False
        }
    finally:
        tokenizer.padding_side = old_side
    return outputs
