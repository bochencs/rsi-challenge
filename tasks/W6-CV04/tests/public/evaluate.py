"""R3-R6: offline public evaluator; the private entry point reuses this protocol.

Usage: python evaluate.py --submission /submission --output result.json
Only numeric tensors are read from the submission. This file never writes the
Harbor reward channel. Author runs may override immutable model/data locations.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
# Works under python -I; never add the submission to sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from metric import score
from checkpoint import CandidateInvalid, pristine, import_checkpoint


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value, allow_nan=False, sort_keys=True)+'\n')
    os.replace(temporary, path)


def seed_runtime():
    import numpy as np
    import torch
    random.seed(913)
    np.random.seed(913)
    torch.manual_seed(913)
    torch.cuda.manual_seed_all(913)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def dependencies():
    import importlib.metadata as metadata
    expected = {'transformers': '4.46.3', 'torch': '2.7.1',
                'safetensors': '0.4.5', 'soundfile': '0.12.1'}
    versions = {}
    for name, version in expected.items():
        versions[name] = metadata.version(name)
        if versions[name].split('+')[0] != version:
            raise RuntimeError('R4/R6: dependency version mismatch: '+name)
    return versions


def load_corpus(root, split):
    import numpy as np
    root = Path(root)
    count = {'dev': 64, 'final': 96}[split]
    audio_path, text_path = root/(split+'.npz'), root/(split+'.jsonl')
    with np.load(audio_path, allow_pickle=False) as z:
        if set(z.files) != {'audio', 'offsets'}:
            raise RuntimeError('R3: incorrect authoritative audio keys')
        audio, offsets = z['audio'], z['offsets']
    rows = [json.loads(line) for line in text_path.read_text().splitlines()]
    if (audio.dtype != np.float32 or audio.ndim != 1 or
        offsets.dtype != np.int64 or offsets.shape != (count+1,) or
        offsets[0] != 0 or offsets[-1] != len(audio) or
        not np.isfinite(audio).all() or np.max(np.abs(audio)) > 1.000001 or
        np.any(np.diff(offsets) < 32000) or np.any(np.diff(offsets) > 192000) or
        len(rows) != count):
        raise RuntimeError('R1/R3: invalid authoritative corpus')
    if any(set(r) != {'id', 'text'} or not isinstance(r['text'], str) or
           not r['text'].strip() for r in rows):
        raise RuntimeError('R1/R3: invalid authoritative transcript rows')
    if len({str(r['id']) for r in rows}) != count:
        raise RuntimeError('R1/R3: duplicate authoritative IDs')
    hashes = {}
    for p in (audio_path, text_path):
        with p.open('rb') as f:
            hashes[p.name] = hashlib.file_digest(f, 'sha256').hexdigest()
    return audio, offsets, rows, hashes


def run(submission, model_dir, data_root, split='dev', audit_path=None):
    started = time.monotonic()
    evidence = {'requirements': ['R3_assets', 'R4_model', 'R5_scoring', 'R6_runtime'],
                'protocol': 'whisper-fp32-batch8-greedy128-v1',
                'split': split, 'seed': 913, 'candidate_code_executed': False,
                'completed': False}
    artifact = None
    result = {'task_id': 'W6-CV04', 'validity': None, 'failure_category': None,
              'metrics': None, 'reward': None, 'artifact': None,
              'execution_evidence': evidence}
    try:
        import torch
        evidence['dependencies'] = dependencies()
        if not torch.cuda.is_available():
            raise RuntimeError('R6: CUDA GPU unavailable')
        if torch.version.cuda != '12.8':
            raise RuntimeError('R4/R6: CUDA 12.8 required')
        evidence['gpu'] = torch.cuda.get_device_name(0)
        evidence['gpu_count'] = torch.cuda.device_count()
        evidence['cuda'] = torch.version.cuda
        if evidence['gpu_count'] != 1 or not any(model in evidence['gpu'].upper() for model in ('H100', 'RTX PRO 6000')):
            raise RuntimeError('R6: declared single H100 or RTX PRO 6000 hardware unavailable')
        seed_runtime()
        processor, model, provenance = pristine(model_dir)
        evidence['base'] = provenance
        artifact = import_checkpoint(model, Path(submission)/'model.safetensors')
        result['artifact'] = artifact
        audio, offsets, rows, data_hashes = load_corpus(data_root, split)
        # Never put private data hashes, individual predictions, IDs, or labels
        # into agent-visible feedback. Author audit is a separate root-only file.
        if split == 'dev':
            evidence['data_sha256'] = data_hashes
        model = model.to(device='cuda', dtype=torch.float32).eval()
        hypotheses = []
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        inference_start = time.monotonic()
        with torch.inference_mode():
            for start in range(0, len(rows), 8):
                waveforms = [audio[offsets[i]:offsets[i+1]]
                             for i in range(start, min(start+8, len(rows)))]
                batch = processor(waveforms, sampling_rate=16000,
                                  return_tensors='pt', padding='max_length',
                                  max_length=480000, truncation=True)
                features = batch.input_features
                if tuple(features.shape[1:]) != (80, 3000):
                    raise RuntimeError('R5: incorrect trusted feature padding')
                generated = model.generate(features.to('cuda', dtype=torch.float32),
                                           do_sample=False, num_beams=1,
                                           max_new_tokens=128)
                hypotheses.extend(processor.batch_decode(generated, skip_special_tokens=True))
        torch.cuda.synchronize()
        evidence['inference_wall_seconds'] = time.monotonic()-inference_start
        evidence['peak_cuda_allocated_bytes'] = torch.cuda.max_memory_allocated()
        metrics = score([r['text'] for r in rows], hypotheses)
        result.update(validity=True, metrics=metrics, reward=1/(1+metrics['wer']))
        evidence['completed'] = True
        if audit_path:
            if split != 'final':
                raise RuntimeError('R3/R5: private audit only for final')
            audit_path = Path(audit_path)
            audit_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            noise_path = Path(data_root)/'final.audit.json'
            noise = json.loads(noise_path.read_text())
            kinds = noise['clips']
            if len(kinds) != len(rows) or any(str(a['id']) != str(b['id']) for a, b in zip(kinds, rows)):
                raise RuntimeError('R2/R3: author audit alignment mismatch')
            by_kind = {}
            for kind in ('white', 'pink'):
                idx = [i for i, r in enumerate(kinds) if r['kind'] == kind]
                if len(idx) != 48:
                    raise RuntimeError('R2: unbalanced authoritative final noise')
                by_kind[kind] = score([rows[i]['text'] for i in idx], [hypotheses[i] for i in idx])
            write_json(audit_path, {'data_sha256': data_hashes, 'per_noise_kind': by_kind,
                                   'artifact': artifact, 'metrics': metrics})
            audit_path.chmod(0o600)
    except CandidateInvalid as exc:
        result.update(validity=False, failure_category='candidate_invalid',
                      reward=0.0, artifact=exc.artifact or artifact,
                      failure_requirement='R4_model', reason=str(exc))
    except Exception as exc:
        # Missing data/dependencies, OOM, and runtime failures are NOT zero WER,
        # invalid checkpoints, or zero-reward observations.
        result.update(validity=None, failure_category='infrastructure_error',
                      metrics=None, reward=None, artifact=artifact,
                      failure_requirement='R6_runtime',
                      reason=type(exc).__name__)
        evidence['completed'] = False
    evidence['trusted_wall_seconds'] = time.monotonic()-started
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--submission', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--model-dir', default='/task/model')
    p.add_argument('--data-root', default='/task/data')
    a = p.parse_args()
    result = run(a.submission, a.model_dir, a.data_root)
    write_json(a.output, result)
    return 2 if result['failure_category'] == 'infrastructure_error' else 0


if __name__ == '__main__':
    raise SystemExit(main())
