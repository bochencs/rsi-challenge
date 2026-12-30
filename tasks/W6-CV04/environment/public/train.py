"""Offline training and public-dev evaluation; not the final hidden grader."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
import unicodedata

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import WhisperForConditionalGeneration, WhisperProcessor

MODEL_FILES = {
    'README.md': (14861, '2c16aa1960e7364fb763e2e7f61f617909e9cee0'),
    'added_tokens.json': (34604, '0b661e7eeafa60f4366f802cc18d99a08574861c'),
    'config.json': (1937, '31c9f364d610705cd391e465d49df5f8e77fd868'),
    'generation_config.json': (1621, '974cd4239d99b2a5e21151e9d5023f073bbfc4d6'),
    'merges.txt': (456318, '226b0752cac7789c48f0cb3ec53eda48b7be36cc'),
    'normalizer.json': (52666, 'dd6ae819ad738ac1a546e9f9282ef325c33b9ea0'),
    'preprocessor_config.json': (184990, 'c2048dfa9fd94a052e62e908d2c4dfb18534b4d2'),
    'special_tokens_map.json': (1830, '7e6b5b4f006274b7085b597005a9ad73c639eb80'),
    'tokenizer.json': (2405679, 'b5bd266de2f9b9a68efe13fb48ac6830ca71c0bb'),
    'tokenizer_config.json': (805, '6b53d4f2b480c9267ffc419c7628159d25f3072a'),
    'vocab.json': (798156, '84ef7fb594b5c0979e48bdeddb60a0adef33df0b'),
}
BASE_SHA256 = 'db59695928ded6043adaef491a53ef4e12da9611184d77c53baa691a60b958ad'
LIMIT = 256 * 1024 * 1024


class InvalidCheckpoint(ValueError):
    pass


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def verify_base(directory):
    root = Path(directory)
    for name, (size, identity) in MODEL_FILES.items():
        p = root / name
        if not p.is_file() or p.stat().st_size != size:
            raise RuntimeError('trusted asset missing/wrong size: ' + str(p))
        raw = p.read_bytes()
        digest = hashlib.sha1(b'blob ' + str(len(raw)).encode('ascii') + b'\0' + raw).hexdigest()
        if digest != identity:
            raise RuntimeError('trusted asset identity mismatch: ' + str(p))
    p = root / 'model.safetensors'
    if not p.is_file() or p.stat().st_size != 151060136 or sha256_file(p) != BASE_SHA256:
        raise RuntimeError('trusted model.safetensors identity mismatch or missing')


def seed_all():
    random.seed(913)
    np.random.seed(913)
    torch.manual_seed(913)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(913)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def load_base(directory):
    verify_base(directory)
    processor = WhisperProcessor.from_pretrained(str(directory), local_files_only=True)
    model = WhisperForConditionalGeneration.from_pretrained(
        str(directory), local_files_only=True, use_safetensors=True,
        torch_dtype=torch.float32, attn_implementation='eager')
    model.tie_weights()
    return processor, model


def alias_groups(model):
    groups = {}
    for name, tensor in model.state_dict().items():
        key = (tensor.untyped_storage().data_ptr(), tensor.storage_offset(),
               tuple(tensor.shape), tuple(tensor.stride()))
        groups.setdefault(key, []).append(name)
    return list(groups.values())


def export_model(model, output):
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors = {k: v.detach().to(device='cpu', dtype=torch.float32).contiguous().clone()
               for k, v in model.state_dict().items()}
    if any(not torch.isfinite(v).all().item() for v in tensors.values()):
        raise ValueError('cannot export nonfinite model')
    temp = path.with_name(path.name + '.partial')
    save_file(tensors, str(temp), metadata={'format': 'pt'})
    if temp.stat().st_size > LIMIT:
        temp.unlink()
        raise ValueError('checkpoint exceeds 256 MiB')
    os.replace(temp, path)


def load_candidate(model, path):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise InvalidCheckpoint('missing or nonregular checkpoint')
    if path.stat().st_size > LIMIT:
        raise InvalidCheckpoint('checkpoint exceeds 256 MiB')
    expected = model.state_dict()
    groups = alias_groups(model)
    state = {}
    try:
        with safe_open(str(path), framework='pt', device='cpu') as f:
            keys = set(f.keys())
            if keys - set(expected):
                raise InvalidCheckpoint('unknown tensor keys')
            for name in keys:
                sl = f.get_slice(name)
                if tuple(sl.get_shape()) != tuple(expected[name].shape):
                    raise InvalidCheckpoint('shape mismatch: ' + name)
                if sl.get_dtype() not in ('F16', 'BF16', 'F32'):
                    raise InvalidCheckpoint('unsupported dtype: ' + name)
                tensor = f.get_tensor(name)
                if not torch.isfinite(tensor).all().item():
                    raise InvalidCheckpoint('nonfinite tensor: ' + name)
                state[name] = tensor.to(dtype=torch.float32)
    except InvalidCheckpoint:
        raise
    except (OSError, ValueError, RuntimeError) as exc:
        raise InvalidCheckpoint('unreadable safetensors: ' + str(exc)) from exc
    for group in groups:
        present = [k for k in group if k in state]
        if not present:
            raise InvalidCheckpoint('missing independent tensor: ' + group[0])
        representative = state[present[0]]
        for name in present[1:]:
            if not torch.equal(representative, state[name]):
                raise InvalidCheckpoint('ambiguous tied weights: ' + ', '.join(group))
        for name in group:
            state[name] = representative
    model.load_state_dict(state, strict=True)
    model.tie_weights()


def read_split(root, split):
    root = Path(root)
    rows = [json.loads(line) for line in (root / (split + '.jsonl')).read_text().splitlines()]
    count = {'train': 300, 'dev': 64}[split]
    if len(rows) != count or len({x['id'] for x in rows}) != count:
        raise ValueError('incorrect public row count or duplicate id')
    if any(not isinstance(x['text'], str) or not x['text'].strip() for x in rows):
        raise ValueError('invalid transcript')
    with np.load(root / (split + '.npz'), allow_pickle=False) as archive:
        wanted = {'clean', 'noisy', 'offsets'} if split == 'train' else {'audio', 'offsets'}
        if set(archive.files) != wanted:
            raise ValueError('incorrect NPZ keys')
        offsets = archive['offsets']
        if offsets.dtype != np.int64 or offsets.shape != (count + 1,) or offsets[0] != 0:
            raise ValueError('invalid offsets')
        lengths = np.diff(offsets)
        if np.any(lengths < 32000) or np.any(lengths > 192000):
            raise ValueError('invalid clip duration')
        arrays = {}
        for key in wanted - {'offsets'}:
            x = archive[key]
            if x.dtype != np.float32 or x.ndim != 1 or len(x) != offsets[-1] or not np.isfinite(x).all():
                raise ValueError('invalid audio array: ' + key)
            arrays[key] = x
    audio = arrays['noisy' if split == 'train' else 'audio']
    clips = [audio[offsets[i]:offsets[i + 1]] for i in range(count)]
    return clips, rows


def normalize(text):
    text = unicodedata.normalize('NFKC', text).casefold()
    tokens = re.findall(r"[a-z0-9']+", text)
    return ' '.join(token for token in tokens if token.strip("'"))


def word_edits(reference, hypothesis):
    # Tuple order is distance, substitutions, deletions, insertions.
    # Equal-cost ties prefer substitution, then deletion, then insertion.
    r, h = reference.split(), hypothesis.split()
    previous = [(j, 0, 0, j) for j in range(len(h) + 1)]
    for i, rw in enumerate(r, 1):
        current = [(i, 0, i, 0)]
        for j, hw in enumerate(h, 1):
            if rw == hw:
                current.append(previous[j - 1])
            else:
                d, s, de, ins = previous[j - 1]
                sub = (d + 1, s + 1, de, ins)
                d, s, de, ins = previous[j]
                delete = (d + 1, s, de + 1, ins)
                d, s, de, ins = current[j - 1]
                insert = (d + 1, s, de, ins + 1)
                current.append(min((sub, delete, insert), key=lambda v: v[0]))
        previous = current
    _, s, d, i = previous[-1]
    return s, d, i, len(r)


def metrics(references, hypotheses):
    if len(references) != len(hypotheses) or not references:
        raise ValueError('metric input mismatch')
    totals = np.zeros(4, dtype=np.int64)
    exact = 0
    for ref, hyp in zip(references, hypotheses):
        ref, hyp = normalize(ref), normalize(hyp)
        totals += np.array(word_edits(ref, hyp), dtype=np.int64)
        exact += int(ref == hyp)
    s, d, i, n = map(int, totals)
    if n == 0:
        raise ValueError('no normalized reference words')
    wer = (s + d + i) / n
    return {'wer': wer, 'reward': 1 / (1 + wer), 'word_accuracy': 1 - wer,
            'utterance_exact_match': exact / len(references), 'exact_utterances': exact,
            'utterances': len(references), 'S': s, 'D': d, 'I': i, 'N': n}


def require_cuda():
    if not torch.cuda.is_available():
        raise RuntimeError('infrastructure: CUDA GPU unavailable')
    return torch.device('cuda')


def feature_batch(processor, clips):
    return processor.feature_extractor(
        clips, sampling_rate=16000, padding='max_length', max_length=480000,
        truncation=True, return_attention_mask=True, return_tensors='pt')


def evaluate_dev(submission, output, model_dir='/task/model', data_root='/task/data'):
    from evaluate import run
    result = run(submission, model_dir, data_root)
    write_json(output, result)
    return result


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def evaluate_main(argv=None):
    parser = argparse.ArgumentParser(description='Public dev only; numeric checkpoint evaluation')
    parser.add_argument('--submission', default='/submission')
    parser.add_argument('--output', required=True)
    parser.add_argument('--model-dir', default='/task/model')
    parser.add_argument('--data-root', default='/task/data')
    args = parser.parse_args(argv)
    try:
        result = evaluate_dev(args.submission, args.output, args.model_dir, args.data_root)
    except InvalidCheckpoint as exc:
        write_json(args.output, {'status': 'invalid_checkpoint', 'error': str(exc)})
        raise SystemExit(2)
    except Exception as exc:
        write_json(args.output, {'status': 'infrastructure_error', 'error': type(exc).__name__ + ': ' + str(exc)})
        raise
    print(json.dumps({k: v for k, v in result.items() if k != 'predictions'}, allow_nan=False))


def train(args):
    if args.steps < 1 or args.micro_batch < 1 or args.accumulation < 1:
        raise ValueError('steps and batch sizes must be positive')
    if args.lr <= 0 or not 0 <= args.warmup_steps <= args.steps:
        raise ValueError('invalid learning rate or warmup')
    seed_all()
    device = require_cuda()
    processor, model = load_base(args.model_dir)
    clips, rows = read_split(args.data_root, 'train')
    # Deterministic public audio preprocessing is done once, not at import.
    feature_chunks, attention_chunks = [], []
    for start in range(0, len(clips), 8):
        batch = feature_batch(processor, clips[start:start + 8])
        feature_chunks.append(batch.input_features)
        attention_chunks.append(batch.attention_mask)
    features = torch.cat(feature_chunks)
    attention = torch.cat(attention_chunks)
    del feature_chunks, attention_chunks, clips
    tokens = []
    for row in rows:
        ids = processor.tokenizer(row['text'], add_special_tokens=True).input_ids
        if ids and ids[0] == model.config.decoder_start_token_id:
            ids = ids[1:]
        if not ids or len(ids) > model.config.max_target_positions:
            raise ValueError('transcript cannot be represented without truncation: ' + row['id'])
        tokens.append(ids)
    model.to(device=device, dtype=torch.float32)
    model.config.use_cache = False
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999),
                                  eps=1e-8, weight_decay=args.weight_decay)
    rng = np.random.default_rng(913)
    order = rng.permutation(len(rows))
    cursor = 0

    def take_indices():
        nonlocal order, cursor
        result = []
        for _ in range(args.micro_batch):
            if cursor == len(order):
                order = rng.permutation(len(rows))
                cursor = 0
            result.append(int(order[cursor]))
            cursor += 1
        return result

    started = time.monotonic()
    for step in range(args.steps):
        if step < args.warmup_steps:
            multiplier = (step + 1) / max(1, args.warmup_steps)
        else:
            progress = (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
            multiplier = 0.5 * (1 + math.cos(math.pi * progress))
        for group in optimizer.param_groups:
            group['lr'] = args.lr * multiplier
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for _ in range(args.accumulation):
            indices = take_indices()
            encoded = processor.tokenizer.pad(
                [{'input_ids': tokens[i]} for i in indices],
                padding=True, return_attention_mask=True, return_tensors='pt')
            labels = encoded.input_ids.masked_fill(encoded.attention_mask.ne(1), -100)
            # Labels are shifted right internally. Mask must describe shifted
            # decoder inputs, including the start token, rather than targets.
            decoder_mask = torch.cat((torch.ones_like(encoded.attention_mask[:, :1]),
                                      encoded.attention_mask[:, :-1]), dim=1)
            result = model(input_features=features[indices].to(device),
                           attention_mask=attention[indices].to(device),
                           labels=labels.to(device), decoder_attention_mask=decoder_mask.to(device),
                           use_cache=False)
            loss = result.loss
            if not torch.isfinite(loss).item():
                raise RuntimeError('nonfinite training loss')
            loss_sum += float(loss.detach()) / args.accumulation
            (loss / args.accumulation).backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        print(json.dumps({'step': step + 1, 'loss': loss_sum,
                          'lr': optimizer.param_groups[0]['lr'], 'gradient_norm': float(norm),
                          'elapsed_seconds': time.monotonic() - started}), flush=True)
    model.config.use_cache = True
    export_model(model, args.output)
    print(json.dumps({'checkpoint': str(args.output), 'sha256': sha256_file(args.output),
                      'full_model_training': True, 'effective_batch': args.micro_batch * args.accumulation,
                      'optimizer_steps': args.steps}), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Offline full-model acoustic fine-tuning')
    parser.add_argument('--data-root', default='/task/data')
    parser.add_argument('--model-dir', default='/task/model')
    parser.add_argument('--output', default='/submission/model.safetensors')
    parser.add_argument('--steps', type=int, default=64)
    parser.add_argument('--micro-batch', type=int, default=2)
    parser.add_argument('--accumulation', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--warmup-steps', type=int, default=8)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    train(parser.parse_args(argv))


if __name__ == '__main__':
    main()
