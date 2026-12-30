"""FI02 adapter for the supplied, separately qualified CPU worker boundary.

Only released records, origins, asset IDs and the public algorithm seed cross
into a worker. Scientific scoring remains in fi02_core in the trusted parent.
"""
import hashlib
import json
from pathlib import Path
import shutil
import time
import numpy as np

from fi02_core import ALGORITHM_SEED, CandidateError, InfrastructureError
from runtime.cpu_worker import RootFactory, Worker, WorkerFailure, copy_regular_tree

CANDIDATE_RUNTIME_FAILURES = {
    'worker_deadline': ('candidate_timeout', 'REQ-06'),
    'worker_exited': ('candidate_missing_response', 'REQ-06'),
    'worker_exited_incomplete': ('candidate_missing_response', 'REQ-06'),
    'worker_message_overflow': ('candidate_protocol', 'REQ-06'),
    'worker_json_invalid': ('candidate_protocol', 'REQ-06'),
}
OUTPUT_FAILURES = {
    'output_dtype_or_type', 'output_shape', 'output_nonfinite',
}


def translate_runtime(exc):
    message = str(exc)
    if message in CANDIDATE_RUNTIME_FAILURES:
        category, requirement = CANDIDATE_RUNTIME_FAILURES[message]
        return CandidateError(category, requirement)
    return InfrastructureError('CPU worker infrastructure failure')


class FinalFactory:
    def __init__(self, candidate, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.source = self.directory / 'submission-snapshot'
        candidate = Path(candidate)
        if not (candidate / 'candidate.py').is_file():
            raise CandidateError('missing_candidate_source', 'REQ-03')
        try:
            manifest = copy_regular_tree(candidate, self.source)
        except WorkerFailure as exc:
            if str(exc) in {'artifact_directory_invalid', 'artifact_symlink_or_special'}:
                raise CandidateError('unsupported_submission_entry', 'REQ-05') from exc
            raise InfrastructureError('Cannot freeze submitted source') from exc
        canonical = json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode()
        self.artifact_identity = {
            'kind': 'sorted-path-content-manifest-v1',
            'sha256': hashlib.sha256(canonical).hexdigest(),
            'regular_files': len(manifest),
        }
        try:
            self.roots = RootFactory(self.directory / 'runtime')
        except (WorkerFailure, OSError) as exc:
            raise InfrastructureError('Cannot prepare CPU runtime libraries') from exc
        self.limit = 900.0
        self.completed_seconds = 0.0
        self.active_started = None
        self.active = None
        self.panel_evidence = []
        self.worker_script = Path(__file__).with_name('fi02_final_worker.py')
        self.protocol_script = Path(__file__).parent / 'runtime/data_protocol.py'

    @property
    def elapsed(self):
        active = 0.0 if self.active_started is None else time.monotonic() - self.active_started
        return self.completed_seconds + active

    def _finish(self):
        if self.active_started is not None:
            self.completed_seconds += time.monotonic() - self.active_started
            self.active_started = None
        self.active = None

    def open(self, asset_ids, algorithm_seed):
        if self.active is not None or self.active_started is not None:
            raise InfrastructureError('Overlapping final panels')
        if algorithm_seed != ALGORITHM_SEED:
            raise InfrastructureError('REQ-02: algorithm seed source changed')
        if self.elapsed >= self.limit:
            raise CandidateError('candidate_timeout', 'REQ-06')
        self.active_started = time.monotonic()
        root = None
        transport = None
        try:
            root, uid = self.roots.create(source=self.source, worker_script=self.worker_script)
            # RootFactory copies a single entrypoint. Install the supplied data-only
            # protocol beside it, from trusted runtime bytes, not the submission.
            shutil.copyfile(self.protocol_script, root / 'runner/data_protocol.py')
            (root / 'runner/data_protocol.py').chmod(0o444)
            if self.elapsed >= self.limit:
                raise CandidateError('candidate_timeout', 'REQ-06')
            deadline = time.monotonic() + self.limit - self.elapsed
            transport = Worker(root, uid, deadline=deadline)
            worker = FinalWorker(self, transport, root, len(asset_ids))
            self.active = worker
            worker.request({'op': 'init', 'asset_ids': list(asset_ids), 'seed': algorithm_seed})
            return worker
        except BaseException as exc:
            # Worker.__init__ owns cleanup if it fails before returning. Once it
            # returns, all subsequent failures use the same explicit close path.
            if self.active is not None:
                self.active.close()
            else:
                if transport is not None:
                    try:
                        transport.close()
                    except (WorkerFailure, OSError) as cleanup_exc:
                        raise InfrastructureError('CPU worker cleanup failed') from cleanup_exc
                # Do not erase evidence after an infrastructure/containment error.
                if root is not None and isinstance(exc, CandidateError):
                    shutil.rmtree(root)
                self._finish()
            if isinstance(exc, WorkerFailure):
                raise translate_runtime(exc) from exc
            if isinstance(exc, OSError):
                raise InfrastructureError('CPU worker startup failed') from exc
            raise

    def close(self):
        if self.active is not None:
            self.active.close()


class FinalWorker:
    def __init__(self, factory, transport, root, dimension):
        self.factory = factory
        self.transport = transport
        self.root = root
        self.dimension = dimension
        self.closed = False

    def request(self, message):
        try:
            response = self.transport.json(message)
        except WorkerFailure as exc:
            raise translate_runtime(exc) from exc
        except (BrokenPipeError, ConnectionResetError) as exc:
            raise CandidateError('candidate_missing_response', 'REQ-06') from exc
        except OSError as exc:
            raise InfrastructureError('CPU worker transport failed') from exc
        if not isinstance(response, dict) or type(response.get('ok')) is not bool:
            raise CandidateError('candidate_protocol', 'REQ-06')
        if not response['ok']:
            category = response.get('category')
            if category in OUTPUT_FAILURES:
                raise CandidateError(category, 'REQ-04')
            if category == 'candidate_exception':
                raise CandidateError(category, 'REQ-06')
            raise CandidateError('candidate_protocol', 'REQ-06')
        return response

    def step(self, origin, records):
        response = self.request({'op': 'step', 'origin': origin, 'records': records})
        try:
            values = response['matrix']
            if (response.get('dtype') != 'float64'
                    or not isinstance(values, list) or len(values) != self.dimension
                    or any(not isinstance(row, list) or len(row) != self.dimension for row in values)
                    or any(type(value) not in (int, float) for row in values for value in row)):
                raise ValueError('matrix encoding')
            matrix = np.array(values, dtype=np.float64)
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            raise CandidateError('output_encoding', 'REQ-04') from exc
        # All remaining numerical rules, including finiteness, symmetry,
        # eigenvalue tolerance and Cholesky, are independently enforced by core.
        return matrix

    def close(self):
        if self.closed:
            return
        try:
            self.transport.close()
        except (WorkerFailure, OSError) as exc:
            raise InfrastructureError('CPU worker cleanup failed') from exc
        evidence = self.transport.evidence()
        try:
            shutil.rmtree(self.root)
        except OSError as exc:
            raise InfrastructureError('Cannot remove panel-private filesystem') from exc
        evidence['panel_filesystem_removed'] = True
        evidence['timing_scope'] = 'root preparation through process and filesystem cleanup; includes unquiesced inter-request time'
        evidence['aggregate_panel_seconds'] = time.monotonic() - self.factory.active_started
        self.factory.panel_evidence.append(evidence)
        self.closed = True
        self.factory._finish()
        if self.factory.elapsed > self.factory.limit:
            raise CandidateError('candidate_timeout', 'REQ-06')
