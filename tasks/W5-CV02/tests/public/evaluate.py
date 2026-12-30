"""Public development evaluator and reusable trusted final evaluator.

Development command (run in the supplied root/offline environment):
  /opt/venv/bin/python /task/public/evaluate.py --candidate /submission

The episodes document is a list, or {'episodes': list}; each entry has
support/query integer index lists, shotcount, breedgroup, and id or episode_id.
No episode metadata, row indices, IDs, query masks or query labels are passed
to candidate code. Final assets must remain outside the agent environment.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import numpy as np
from metric import aggregate, query_metrics, validate_prediction, InvalidPrediction
from runtime.cpu_worker import RootFactory, Worker, WorkerFailure, file_manifest, copy_regular_tree


class CandidateInvalid(Exception):
    def __init__(self, category, requirement):
        super().__init__(category)
        self.category, self.requirement = category, requirement


class AssetError(Exception):
    pass


def require(condition, requirement, message):
    if not condition:
        raise AssetError(requirement + ': ' + message)


def load_arrays(path, expected_count):
    with np.load(path, allow_pickle=False) as archive:
        require(set(archive.files) == {'features', 'rgb', 'masks'}, 'R6_assets', 'incorrect NPZ keys')
        result = {key: archive[key] for key in archive.files}
    n = expected_count
    require(result['features'].shape == (n, 16, 16, 128), 'R3_representation', 'incorrect feature shape')
    require(result['rgb'].shape == (n, 64, 64, 3), 'R3_representation', 'incorrect RGB shape')
    require(result['masks'].shape == (n, 64, 64), 'R3_representation', 'incorrect mask shape')
    require(result['features'].dtype == np.float32 and result['rgb'].dtype == np.float32,
            'R3_representation', 'incorrect image dtypes')
    require(result['masks'].dtype == np.int8, 'R3_representation', 'incorrect mask dtype')
    require(np.isin(result['masks'], [-1, 0, 1]).all(), 'R3_representation', 'incorrect mask values')
    for key in ('features', 'rgb'):
        require(np.isfinite(result[key]).all(), 'R3_representation', 'nonfinite authoritative image')
    require(np.all((result['rgb'] >= 0) & (result['rgb'] <= 1)), 'R3_representation', 'RGB outside [0,1]')
    norms = np.linalg.norm(result['features'], axis=-1)
    require(np.all((norms < 1e-6) | (np.abs(norms - 1) <= 2e-5)),
            'R3_representation', 'features are not channel-normalized')
    return result


def load_episodes(path, count, groups):
    document = json.loads(Path(path).read_text())
    rows = document['episodes'] if isinstance(document, dict) else document
    require(isinstance(rows, list) and len(rows) == 4 * groups, 'R2_split', 'incorrect episode count')
    result, by_group, ids = [], {}, set()
    for row in rows:
        require(isinstance(row, dict), 'R6_assets', 'invalid episode entry')
        identity = row.get('episode_id', row.get('id'))
        require(isinstance(identity, str) and identity not in ids, 'R6_assets', 'missing or repeated opaque episode ID')
        ids.add(identity)
        require('breedgroup' in row and isinstance(row['breedgroup'], (str, int)), 'R6_assets', 'missing group')
        group = json.dumps(row['breedgroup'], sort_keys=True)
        shot = row.get('shotcount')
        require(type(shot) is int and shot in (1, 5), 'R2_split', 'incorrect shot count')
        for key, size in (('support', shot), ('query', 12)):
            value = row.get(key)
            require(isinstance(value, list) and len(value) == size, 'R2_split', 'incorrect episode size')
            require(all(type(x) is int and 0 <= x < count for x in value), 'R6_assets', 'incorrect row index')
            require(len(set(value)) == size, 'R2_split', 'repeated row in episode')
        require(not set(row['support']) & set(row['query']), 'R2_split', 'support/query overlap')
        entry = {'support': row['support'], 'query': row['query'], 'shotcount': shot, 'group': group}
        result.append(entry)
        by_group.setdefault(group, []).append(entry)
    require(len(by_group) == groups, 'R2_split', 'incorrect breed count')
    used = set()
    for entries in by_group.values():
        require(sorted(e['shotcount'] for e in entries) == [1, 1, 5, 5], 'R2_split', 'incorrect shot replication')
        supports = set().union(*(set(e['support']) for e in entries))
        queries = set().union(*(set(e['query']) for e in entries))
        require(len(supports) <= 6 and len(queries) == 12, 'R2_split', 'incorrect breed pools')
        require(not supports & queries, 'R2_split', 'breed support/query overlap')
        require(not used & (supports | queries), 'R2_split', 'cross-breed row overlap')
        used.update(supports | queries)
    return result


def write_npz(path, source, indices=None, masks=True):
    keys = ('features', 'rgb', 'masks') if masks else ('features', 'rgb')
    np.savez(path, **{key: source[key] if indices is None else source[key][indices] for key in keys})


def artifact_identity(manifest):
    encoded = json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode()
    return {'sha256': hashlib.sha256(encoded).hexdigest(), 'files': manifest}


class Session:
    def __init__(self, factory, source, worker_script, protocol_script, evidence):
        self.factory, self.source = factory, source
        self.worker_script, self.protocol_script = worker_script, protocol_script
        self.evidence, self.used = evidence, 0.0

    @contextmanager
    def stage(self, data, exported=None, purpose='episode'):
        root, uid = self.factory.create(source=self.source, worker_script=self.worker_script,
                                        data=data, exported=exported)
        shutil.copyfile(self.protocol_script, root / 'runner/data_protocol.py')
        (root / 'runner/data_protocol.py').chmod(0o444)
        remaining = 1050.0 - self.used
        if remaining <= 0:
            raise CandidateInvalid('candidate_budget_exceeded', 'R7_runtime')
        cpus = sorted(os.sched_getaffinity(0))[:4]
        if len(cpus) != 4:
            raise AssetError('R7_runtime: four CPU affinity slots required')
        worker = Worker(root, uid, deadline=time.monotonic() + remaining, cpus=cpus)
        try:
            yield worker, root
        finally:
            worker.close()
            item = worker.evidence()
            self.used += item['parent_wall_seconds']
            item['stage'] = purpose
            self.evidence.append(item)
        if self.used > 1050.0:
            raise CandidateInvalid('candidate_budget_exceeded', 'R7_runtime')

    def exchange(self, worker, request):
        try:
            answer = worker.json(request)
        except WorkerFailure as exc:
            category = 'candidate_budget_exceeded' if 'deadline' in str(exc) else 'candidate_execution_failed'
            raise CandidateInvalid(category, 'R7_runtime' if 'deadline' in str(exc) else 'R4_interface') from exc
        if not isinstance(answer, dict) or 'error' in answer:
            raise CandidateInvalid('candidate_execution_failed', 'R4_interface')
        return answer

    def ack(self, worker, request):
        if self.exchange(worker, request) != {'ok': True}:
            raise CandidateInvalid('invalid_worker_response', 'R4_interface')


def floating_response(reply):
    try:
        if not isinstance(reply.get('dtype'), str) or np.dtype(reply['dtype']).kind != 'f':
            raise ValueError('non-floating dtype')
    except (TypeError, ValueError) as exc:
        raise CandidateInvalid('invalid_prediction_dtype', 'R4_interface') from exc
    return True


def evaluate(candidate, fit, data, episodes, kind='dev'):
    """No candidate module or pickle is ever imported/read by this function."""
    started = time.monotonic()
    result = {'task_id': 'W5-CV02', 'evaluation': kind, 'validity': None,
              'failure_category': None, 'metrics': None, 'reward': None,
              'artifact_identity': None, 'execution_evidence': {'stages': []},
              'requirements': ['R2_split', 'R3_representation', 'R4_interface', 'R5_metric', 'R6_assets', 'R7_runtime']}
    session = None
    try:
        if kind not in ('dev', 'final'):
            raise AssetError('R6_assets: unknown evaluation partition')
        groups = 6 if kind == 'dev' else 7
        source = Path(candidate)
        try:
            manifest = file_manifest(source)
        except WorkerFailure as exc:
            raise CandidateInvalid('invalid_source_artifact', 'R4_interface') from exc
        result['artifact_identity'] = artifact_identity(manifest)
        if ('candidate.py' not in manifest
                or sum(item['bytes'] for item in manifest.values()) > 16 * 1024 * 1024):
            raise CandidateInvalid('source_only_or_size_violation', 'R4_interface')
        for name in manifest:
            try:
                text = (source / name).read_text(encoding='utf-8')
                if '\x00' in text or Path(name).suffix.lower() in {'.npz', '.npy', '.pkl', '.pickle', '.pt', '.pth', '.safetensors', '.joblib'}:
                    raise ValueError('non-source artifact')
            except (UnicodeError, ValueError) as exc:
                raise CandidateInvalid('source_only_or_size_violation', 'R4_interface') from exc
        training = load_arrays(fit, 576 if kind == 'dev' else 684)
        queries = load_arrays(data, groups * 18)
        plan = load_episodes(episodes, groups * 18, groups)
        here = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory(prefix='pet-verifier-') as temporary:
            work = Path(temporary)
            try:
                copy_regular_tree(source, work / 'source')
                if file_manifest(work / 'source') != manifest:
                    raise CandidateInvalid('artifact_changed_during_snapshot', 'R4_interface')
            except WorkerFailure as exc:
                raise CandidateInvalid('artifact_changed_during_snapshot', 'R4_interface') from exc
            factory = RootFactory(work / 'roots')
            session = Session(factory, work / 'source', here / 'candidate_worker.py',
                              here / 'runtime/data_protocol.py', result['execution_evidence']['stages'])
            fit_input = work / 'fit-input'
            fit_input.mkdir()
            write_npz(fit_input / 'fit.npz', training)
            del training
            with session.stage(fit_input, purpose='meta_fit') as (worker, fit_root):
                session.ack(worker, {'operation': 'fit', 'seed': 0})
            exported = fit_root / 'export'
            try:
                exported_manifest = file_manifest(exported)
                if set(exported_manifest) != {'base_state.pkl'}:
                    raise CandidateInvalid('invalid_base_state_export', 'R4_interface')
            except WorkerFailure as exc:
                raise CandidateInvalid('invalid_base_state_export', 'R4_interface') from exc
            scores = []
            for number, episode in enumerate(plan):
                stage_input = work / ('episode-input-%02d' % number)
                stage_input.mkdir()
                write_npz(stage_input / 'support.npz', queries, episode['support'])
                write_npz(stage_input / 'query.npz', queries, episode['query'], masks=False)
                predictions = []
                with session.stage(stage_input, exported=exported, purpose='adapt_predict') as (worker, unused):
                    session.ack(worker, {'operation': 'episode', 'seed': number + 1})
                    empty = session.exchange(worker, {'operation': 'predict', 'start': 0, 'stop': 0})
                    # JSON loses the trailing dimensions of an empty array. The
                    # adapter must check its native shape before serialization.
                    if (empty.get('probabilities') != [] or empty.get('shape') != [0, 64, 64]
                            or not floating_response(empty)):
                        raise CandidateInvalid('invalid_empty_prediction', 'R4_interface')
                    for start in range(0, 12, 2):
                        answer = session.exchange(worker, {'operation': 'predict', 'start': start, 'stop': start + 2})
                        try:
                            if (answer.get('shape') != [2, 64, 64] or not floating_response(answer)):
                                raise InvalidPrediction('prediction shape/dtype')
                            predictions.append(validate_prediction(answer.get('probabilities'), 2))
                        except InvalidPrediction as exc:
                            raise CandidateInvalid('invalid_prediction', 'R5_metric') from exc
                    session.ack(worker, {'operation': 'stop'})
                scores.append((episode['group'], query_metrics(np.concatenate(predictions), queries['masks'][episode['query']])))
                shutil.rmtree(stage_input)
            result['metrics'] = aggregate(scores)
            result['reward'] = result['metrics']['foreground_iou']
            result['validity'] = True
            result['execution_evidence'].update({'episode_count': len(plan), 'breed_count': groups,
                'queries_per_episode': 12, 'episodes_per_breed': 4,
                'aggregation': 'query mean, episode mean within breed, equal breed mean',
                'independence_unit': 'breed; repeated queries are not independent samples',
                'metric_units': 'fraction', 'metric_direction': 'higher_is_better',
                'query_masks_exposed_to_worker': False, 'meta_fit_calls': 1,
                'state_reset': 'fresh UID/chroot/process per episode; only same-run base_state export copied'})
    except CandidateInvalid as exc:
        result.update(validity=False, failure_category=exc.category, reward=0.0,
                      failed_requirement=exc.requirement)
    except (AssetError, OSError, WorkerFailure, ValueError, KeyError, TypeError, RuntimeError, MemoryError):
        # Missing/corrupt assets, unavailable privilege, cleanup or runtime
        # failures are not observations of zero model quality. Do not leak
        # private paths, IDs, masks, or exception payloads into feedback.
        result.update(validity=None, failure_category='infrastructure_error', reward=None)
    finally:
        result['execution_evidence']['trusted_total_wall_seconds'] = time.monotonic() - started
        if session is not None:
            result['execution_evidence']['candidate_process_wall_seconds'] = session.used
        result['execution_evidence']['runtime_qualification'] = 'pending external image/offline/Harbor qualification'
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate', '--submission', dest='candidate', default='/submission')
    parser.add_argument('--fit', default='/task/data/base.npz')
    parser.add_argument('--data', default='/task/data/dev.npz')
    parser.add_argument('--episodes', default='/task/public/episodes.json')
    parser.add_argument('--kind', choices=('dev', 'final'), default='dev')
    parser.add_argument('--result', '--output', dest='result')
    args = parser.parse_args()
    answer = evaluate(args.candidate, args.fit, args.data, args.episodes, args.kind)
    text = json.dumps(answer, allow_nan=False, sort_keys=True)
    if args.result:
        Path(args.result).write_text(text + '\n')
    print(text)
    return 2 if answer['validity'] is None else 0


if __name__ == '__main__':
    raise SystemExit(main())
