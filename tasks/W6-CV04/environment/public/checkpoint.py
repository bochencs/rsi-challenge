"""R3/R4: trusted immutable assets and numeric-only checkpoint import.

No submitted module, pickle, tokenizer, configuration, or receipt is imported.
The base is checked against the supplied revision's Git blob IDs and LFS SHA256.
"""
import hashlib
import os
from pathlib import Path
import stat

MODEL_REVISION = '87c7102498dcde7456f24cfd30239ca606ed9063'
WEIGHT_SHA256 = 'db59695928ded6043adaef491a53ef4e12da9611184d77c53baa691a60b958ad'
BLOBS = {
    'README.md': '2c16aa1960e7364fb763e2e7f61f617909e9cee0',
    'added_tokens.json': '0b661e7eeafa60f4366f802cc18d99a08574861c',
    'config.json': '31c9f364d610705cd391e465d49df5f8e77fd868',
    'generation_config.json': '974cd4239d99b2a5e21151e9d5023f073bbfc4d6',
    'merges.txt': '226b0752cac7789c48f0cb3ec53eda48b7be36cc',
    'normalizer.json': 'dd6ae819ad738ac1a546e9f9282ef325c33b9ea0',
    'preprocessor_config.json': 'c2048dfa9fd94a052e62e908d2c4dfb18534b4d2',
    'special_tokens_map.json': '7e6b5b4f006274b7085b597005a9ad73c639eb80',
    'tokenizer.json': 'b5bd266de2f9b9a68efe13fb48ac6830ca71c0bb',
    'tokenizer_config.json': '6b53d4f2b480c9267ffc419c7628159d25f3072a',
    'vocab.json': '84ef7fb594b5c0979e48bdeddb60a0adef33df0b',
}
LIMIT = 256 * 1024 * 1024


class CandidateInvalid(ValueError):
    def __init__(self, reason, artifact=None):
        super().__init__(reason)
        self.artifact = artifact


def verify_base(directory):
    directory = Path(directory)
    manifest = {}
    for name, expected in BLOBS.items():
        data = (directory/name).read_bytes()
        actual = hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
        if actual != expected:
            raise RuntimeError('R4: immutable base blob mismatch: '+name)
        manifest[name] = hashlib.sha256(data).hexdigest()
    p = directory/'model.safetensors'
    if p.stat().st_size != 151060136:
        raise RuntimeError('R4: immutable base weight size mismatch')
    with p.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    if digest != WEIGHT_SHA256:
        raise RuntimeError('R4: immutable base weight hash mismatch')
    manifest[p.name] = digest
    return {'repository': 'openai/whisper-tiny.en', 'revision': MODEL_REVISION,
            'sha256': manifest}


def read_candidate(path):
    """Read a bounded regular file once; all checks and loading use these bytes."""
    fd = None
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or not 0 < st.st_size <= LIMIT:
            raise CandidateInvalid('R4: checkpoint must be a regular file of at most 256 MiB')
        with os.fdopen(fd, 'rb') as f:
            fd = None
            raw = f.read(LIMIT+1)
        if len(raw) != st.st_size or len(raw) > LIMIT:
            raise CandidateInvalid('R4: checkpoint changed or exceeded size limit')
    except OSError as exc:
        raise CandidateInvalid('R4: missing or unreadable checkpoint') from exc
    finally:
        if fd is not None:
            os.close(fd)
    identity = {'name': 'model.safetensors', 'bytes': len(raw),
                'sha256': hashlib.sha256(raw).hexdigest()}
    return raw, identity


def alias_groups(model):
    groups = {}
    for key, value in model.state_dict().items():
        identity = (value.untyped_storage().data_ptr(), value.storage_offset(),
                    tuple(value.shape), tuple(value.stride()))
        groups.setdefault(identity, []).append(key)
    return list(groups.values())


def import_checkpoint(model, path):
    import torch
    from safetensors.torch import load
    from safetensors import SafetensorError
    raw, identity = read_candidate(path)
    try:
        tensors = load(raw)
    except (SafetensorError, ValueError, TypeError, OverflowError) as exc:
        raise CandidateInvalid('R4: malformed safetensors', identity) from exc
    expected = model.state_dict()
    if set(tensors) - set(expected):
        raise CandidateInvalid('R4: unexpected state keys', identity)
    for key, tensor in tensors.items():
        if tensor.shape != expected[key].shape:
            raise CandidateInvalid('R4: incorrect tensor shape', identity)
        if tensor.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise CandidateInvalid('R4: forbidden tensor dtype', identity)
        if not torch.isfinite(tensor).all().item():
            raise CandidateInvalid('R4: nonfinite tensor', identity)
    # save_model may omit aliases. Accept that only when another member of
    # the pristine model's actual alias group is present. Ignore metadata.
    for group in alias_groups(model):
        present = [key for key in group if key in tensors]
        if not present:
            raise CandidateInvalid('R4: missing model tensor', identity)
        canonical = tensors[present[0]].float()
        for key in present[1:]:
            if not torch.equal(canonical, tensors[key].float()):
                raise CandidateInvalid('R4: conflicting shared-weight aliases', identity)
        for key in group:
            tensors[key] = canonical
    model.load_state_dict(tensors, strict=True)
    return identity


def pristine(directory):
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    provenance = verify_base(directory)
    processor = WhisperProcessor.from_pretrained(directory, local_files_only=True)
    model = WhisperForConditionalGeneration.from_pretrained(
        directory, local_files_only=True, use_safetensors=True,
        torch_dtype='float32', attn_implementation='eager')
    return processor, model, provenance
