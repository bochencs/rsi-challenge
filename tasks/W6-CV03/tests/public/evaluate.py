"""Trusted dev evaluator and reusable final evaluation engine.

Public requirements: R1-R6. No submitted module is imported in this process.
The unchanged runtime primitives must be installed alongside this file.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
import numpy as np
from metric import InvalidScores, retrieval_metrics, validate_mapping, validate_scores
from runtime.cpu_worker import RootFactory, Worker, WorkerFailure, file_manifest

TASK_ID = 'W6-CV03'
SOURCE_LIMIT = 16 * 1024 * 1024


class CandidateInvalid(ValueError):
    pass


class InfrastructureError(RuntimeError):
    pass


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load_split(path):
    try:
        with np.load(path, allow_pickle=False) as z:
            if set(z.files) != {'image_features', 'text_features', 'caption_image_index'}:
                raise ValueError('keys')
            image, text, mapping = (z[k] for k in ('image_features', 'text_features', 'caption_image_index'))
        for a in (image, text):
            if a.dtype != np.dtype('float32') or a.ndim != 2 or a.shape[1] != 512 or not np.isfinite(a).all():
                raise ValueError('R2/R3: feature schema')
            norms = np.linalg.norm(a.astype(np.float64), axis=1)
            if not np.allclose(norms, 1.0, rtol=0, atol=2e-5):
                raise ValueError('R2: feature normalization')
        validate_mapping(mapping, len(image), len(text))
        return image, text, mapping
    except (OSError, ValueError, KeyError) as exc:
        raise InfrastructureError('R1-R3: missing or invalid authoritative assets') from exc


def request(worker, **arrays):
    b = io.BytesIO()
    np.savez(b, **{k: np.asarray(v) for k, v in arrays.items()})
    raw = worker.exchange(b.getvalue())
    try:
        return json.loads(raw, parse_constant=lambda _: (_ for _ in ()).throw(ValueError('constant')))
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise CandidateInvalid('R4/R6: malformed JSON response') from exc


def acknowledgement(reply):
    if not isinstance(reply, dict) or reply != {'ok': True}:
        raise CandidateInvalid('R4/R6: lifecycle acknowledgement')


def score_response(reply, count, n_texts):
    if not isinstance(reply, dict) or set(reply) != {'dtype', 'shape', 'scores'}:
        raise CandidateInvalid('R4/R6: score response fields')
    if reply['shape'] != [count, n_texts]:
        raise CandidateInvalid('R4/R5: score shape')
    try:
        dtype = np.dtype(reply['dtype'])
    except (TypeError, ValueError) as exc:
        raise CandidateInvalid('R4/R5: score dtype') from exc
    if dtype.kind != 'f':
        raise CandidateInvalid('R4/R5: floating dtype required, including empty batch')
    rows = reply['scores']
    if not isinstance(rows, list) or len(rows) != count:
        raise CandidateInvalid('R4/R5: row count')
    for row in rows:
        if not isinstance(row, list) or len(row) != n_texts or any(type(x) is not float for x in row):
            raise CandidateInvalid('R4/R5: floating JSON score matrix required')
    a = np.asarray(rows, dtype=np.float64).reshape(count, n_texts)
    try:
        return validate_scores(a, count, n_texts)
    except InvalidScores as exc:
        raise CandidateInvalid(str(exc)) from exc


def artifact_manifest(source):
    try:
        manifest = file_manifest(source)
    except WorkerFailure as exc:
        raise CandidateInvalid('R4: ' + str(exc)) from exc
    if 'candidate.py' not in manifest or any(Path(k).suffix != '.py' for k in manifest):
        raise CandidateInvalid('R4: export must contain candidate.py and Python source only')
    if sum(x['bytes'] for x in manifest.values()) > SOURCE_LIMIT:
        raise CandidateInvalid('R4: source export exceeds 16 MiB')
    for name in manifest:
        try:
            text = (Path(source) / name).read_text(encoding='utf-8')
            if '\x00' in text:
                raise ValueError('binary source')
        except (UnicodeError, ValueError) as exc:
            raise CandidateInvalid('R4: UTF-8 source required') from exc
    return manifest


def cosine_metrics(image, text, mapping):
    # Same declared gallery and tie rule; no assumed zero baseline score.
    scores = np.empty((len(image), len(text)), dtype=np.float64)
    for start in range(0, len(image), 32):
        scores[start:start + 32] = image[start:start + 32] @ text.T
    return retrieval_metrics(scores, mapping)


def evaluate(source, fit_path, query_path, seed=913, lifecycle_seconds=1050):
    result = {'task_id': TASK_ID, 'valid': None, 'failure_category': None,
              'metrics': None, 'artifact': None, 'execution_evidence': {},
              'requirement_ids': ['R1', 'R2', 'R3', 'R4', 'R5', 'R6']}
    worker = None
    try:
        before = artifact_manifest(source)
        result['artifact'] = before
        train_image, train_text, train_map = load_split(fit_path)
        image, text, mapping = load_split(query_path)
        result['execution_evidence']['asset_sha256'] = {'fit': sha256(fit_path), 'query': sha256(query_path)}
        result['execution_evidence']['gallery_counts'] = {'images': len(image), 'captions': len(text)}
        with tempfile.TemporaryDirectory(prefix='retrieval-verifier-') as temp:
            directory = Path(temp)
            data = directory / 'input-data'
            data.mkdir()
            np.savez(data / 'fit.npz', image_features=train_image, text_features=train_text, caption_image_index=train_map)
            np.savez(data / 'gallery.npz', image_features=image, text_features=text)
            del train_image, train_text, train_map
            factory = RootFactory(directory / 'roots')
            root, uid = factory.create(source=source, worker_script=Path(__file__).with_name('candidate_worker.py'), data=data)
            if file_manifest(root / 'submission') != before:
                raise CandidateInvalid('R4: artifact changed during snapshot')
            cpus = sorted(os.sched_getaffinity(0))[:4]
            if len(cpus) != 4:
                raise InfrastructureError('R6: four available CPUs required')
            started = time.monotonic()
            worker = Worker(root, uid, deadline=started + lifecycle_seconds, cpus=cpus)
            try:
                acknowledgement(request(worker, op=0, seed=seed))
                acknowledgement(request(worker, op=1))
                score_response(request(worker, op=2, indices=np.empty(0, dtype=np.int64)), 0, len(text))
                scores = np.empty((len(image), len(text)), dtype=np.float64)
                starts = list(range(0, len(image), 32))
                # Reverse delivery avoids an implicit requirement for ascending
                # requests. Two repeated blocks check observable order independence.
                for start in reversed(starts):
                    indices = np.arange(start, min(start + 32, len(image)), dtype=np.int64)
                    scores[indices] = score_response(request(worker, op=2, indices=indices), len(indices), len(text))
                for start in dict.fromkeys((starts[0], starts[-1])):
                    indices = np.arange(start, min(start + 32, len(image)), dtype=np.int64)
                    repeat = score_response(request(worker, op=2, indices=indices), len(indices), len(text))
                    if not np.array_equal(repeat, scores[indices]):
                        raise CandidateInvalid('R4: scores depend on request order or mutable scoring state')
            except WorkerFailure as exc:
                raise CandidateInvalid('R4/R6: ' + str(exc)) from exc
            finally:
                worker.close()
                result['execution_evidence']['worker'] = worker.evidence()
                result['execution_evidence']['lifecycle_wall_seconds'] = time.monotonic() - started
            result['metrics'] = retrieval_metrics(scores, mapping)
            baseline = cosine_metrics(image, text, mapping)
            result['metrics']['unadapted_clip_primary'] = baseline['primary']
            result['metrics']['improvement_over_unadapted_clip'] = result['metrics']['primary'] - baseline['primary']
            result['valid'] = True
    except CandidateInvalid as exc:
        result.update(valid=False, failure_category='candidate_invalid', failure_detail=str(exc), metrics=None)
    except InfrastructureError as exc:
        result.update(valid=None, failure_category='infrastructure', failure_detail=str(exc), metrics=None)
    except Exception as exc:
        # No candidate exception text, stderr, paths or label material is echoed.
        result.update(valid=None, failure_category='infrastructure', failure_detail=type(exc).__name__, metrics=None)
    return result


def main():
    parser = argparse.ArgumentParser(description='Fresh-fit public development evaluation (R4-R6).')
    parser.add_argument('--submission', default='/submission')
    parser.add_argument('--train', default='/task/data/train.npz')
    parser.add_argument('--dev', default='/task/data/dev.npz')
    parser.add_argument('--output')
    parser.add_argument('--split', choices=['dev'], default='dev')
    args = parser.parse_args()
    result = evaluate(args.submission, args.train, args.dev)
    raw = json.dumps(result, allow_nan=False, sort_keys=True)
    if args.output:
        Path(args.output).write_text(raw + '\n')
    print(raw)
    return 0 if result['valid'] is True else (2 if result['valid'] is False else 3)


if __name__ == '__main__':
    raise SystemExit(main())
