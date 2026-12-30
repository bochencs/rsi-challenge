"""Public dev evaluator; no final CLI or private-data path override.

Only trusted code imports this module. Submitted Python is imported exclusively
inside the supplied chroot/dropped-UID primitive. REQ-01 through REQ-07.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np
from metric import MetricError, validate_scores, top_k, daily_metrics, pooled_metrics

TASK_ID = 'W3-FI05'
FEATURES = ['TX_AMOUNT', 'TX_TIME_SECONDS', 'TX_TIME_DAYS', 'CUSTOMER_ID', 'TERMINAL_ID', 'TRANSACTION_ID']
DEADLINE_SECONDS = 1050

# Unchanged supplied trusted-parent isolation primitive. In particular, its
# initial environment is not patched: the trusted worker sets threads to four
# before importing numpy or any candidate code.
_PRIMITIVE = r'''"""CPU verifier worker boundary: chroot, separate UID, clean files and data-only IPC.

Runs INSIDE an already isolated, offline, root-owned verifier. It is not a host
sandbox and does not support GPU. Runtime qualification is recorded separately.
No candidate module, checkpoint, pickle or callable crosses into this parent.
"""
from __future__ import annotations

import ctypes
import errno
import hashlib
import json
import os
from pathlib import Path
import selectors
import select
import shutil
import signal
import stat
import struct
import subprocess
import sys
import time

MAX_MESSAGE = 16 * 1024 * 1024
HEADER = struct.Struct("!I")


class WorkerFailure(RuntimeError):
    pass


def file_manifest(root):
    """Reject escape/special entries and identify exact source/export bytes."""
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise WorkerFailure("artifact_directory_invalid")
    output = {}
    for current, directories, files in os.walk(root, followlinks=False):
        for name in directories:
            p = Path(current) / name
            if p.is_symlink() or not p.is_dir():
                raise WorkerFailure("artifact_symlink_or_special")
        for name in files:
            p = Path(current) / name
            if p.is_symlink() or not stat.S_ISREG(p.lstat().st_mode):
                raise WorkerFailure("artifact_symlink_or_special")
            h = hashlib.sha256()
            size = 0
            with p.open("rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(chunk)
                    size += len(chunk)
            output[str(p.relative_to(root))] = {"sha256": h.hexdigest(), "bytes": size}
    return output


def copy_regular_tree(source, destination):
    """Copy only a quiescent, controller-owned snapshot; no hardlinked writes."""
    source, destination = Path(source), Path(destination)
    manifest = file_manifest(source)
    destination.mkdir(parents=True, exist_ok=False)
    for current, directories, _ in os.walk(source, followlinks=False):
        for name in directories:
            (destination / Path(current).relative_to(source) / name).mkdir(parents=True, exist_ok=True)
    for name, expected in manifest.items():
        src, dst = source / name, destination / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        with src.open("rb") as reader, dst.open("xb") as writer:
            shutil.copyfileobj(reader, writer, 1024 * 1024)
        dst.chmod(0o555 if src.stat().st_mode & 0o111 else 0o444)
    if file_manifest(destination) != manifest:
        raise WorkerFailure("artifact_changed_during_snapshot")
    return manifest


def _library_link(source, destination):
    """Libraries come solely from a pristine verifier, never submitted files."""
    source, destination = Path(source), Path(destination)
    if source.is_symlink():
        destination.symlink_to(os.readlink(source))
    elif source.is_dir():
        destination.mkdir()
        for child in source.iterdir():
            _library_link(child, destination / child.name)
    elif source.is_file():
        mode = source.stat().st_mode
        if mode & (stat.S_ISUID | stat.S_ISGID):
            # Privileged utilities are not part of the numerical runtime.
            return
        if mode & (stat.S_IWGRP | stat.S_IWOTH) or source.stat().st_uid != 0:
            raise WorkerFailure("unsafe_runtime_library_mode: " + str(source))
        try:
            os.link(source, destination)
        except OSError as exc:
            if exc.errno != errno.EXDEV:
                raise
            shutil.copy2(source, destination)
    else:
        raise WorkerFailure("unsupported_runtime_library: " + str(source))


class RootFactory:
    """Make a reusable read-only library tree and fresh per-stage data roots."""
    def __init__(self, directory, *, libraries=("/usr", "/opt/venv", "/lib", "/lib64", "/bin")):
        if os.geteuid() != 0:
            raise WorkerFailure("verifier_root_required")
        self.directory = Path(directory)
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=False)
        self.template = self.directory / "libraries"
        self.template.mkdir()
        for location in libraries:
            src = Path(location)
            if not src.exists():
                raise WorkerFailure("runtime_library_missing: " + location)
            dst = self.template / location.lstrip("/")
            dst.parent.mkdir(parents=True, exist_ok=True)
            _library_link(src, dst)
        self.sequence = 0

    def create(self, *, source, worker_script, data=None, exported=None):
        self.sequence += 1
        root = self.directory / ("worker-%04d" % self.sequence)
        root.mkdir(mode=0o755)
        for child in self.template.iterdir():
            _library_link(child, root / child.name)
        copy_regular_tree(source, root / "submission")
        (root / "runner").mkdir()
        shutil.copyfile(worker_script, root / "runner/worker.py")
        (root / "runner/worker.py").chmod(0o444)
        (root / "etc").mkdir()
        (root / "etc/passwd").write_text("root:x:0:0:root:/:/bin/false\nworker:x:65534:65534:worker:/tmp:/bin/false\n")
        (root / "etc/group").write_text("root:x:0:\nworker:x:65534:\n")
        (root / "dev").mkdir()
        # Python/BLAS may open /dev/null; a private regular sink suffices.
        (root / "dev/null").touch(mode=0o666)
        (root / "dev/null").chmod(0o666)
        (root / "tmp").mkdir(mode=0o700)
        (root / "export").mkdir(mode=0o700)
        uid = 60000 + self.sequence
        if uid >= 65000:
            raise WorkerFailure("worker_uid_pool_exhausted")
        for path in (root / "tmp", root / "export"):
            os.chown(path, uid, uid)
        if data:
            copy_regular_tree(data, root / "input")
        if exported:
            # Clean import sees only the exported artifact tree, not fit /tmp.
            (root / "export").rmdir()
            copy_regular_tree(exported, root / "export")
        return root, uid


def _enter(root, uid, cpus, process_limit):
    os.setsid()
    if cpus is not None:
        os.sched_setaffinity(0, set(cpus))
    os.chroot(root)
    os.chdir("/submission")
    os.umask(0o077)
    os.setgroups([])
    os.setgid(uid)
    os.setuid(uid)
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(38, 1, 0, 0, 0) != 0:  # PR_SET_NO_NEW_PRIVS
        raise OSError(ctypes.get_errno(), "no_new_privs")
    import resource
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_NPROC, (process_limit, process_limit))


def _uid_processes(uid):
    result = []
    for item in Path("/proc").iterdir():
        if not item.name.isdigit():
            continue
        try:
            lines = (item / "status").read_text().splitlines()
            owner = next(x for x in lines if x.startswith("Uid:")).split()[1:]
            if str(uid) in owner:
                result.append(int(item.name))
        except (FileNotFoundError, ProcessLookupError, PermissionError, StopIteration):
            continue
    return result


class Worker:
    """Single live process and all descendants share a cumulative deadline."""
    def __init__(self, root, uid, *, deadline, python="/opt/venv/bin/python", cpus=None, process_limit=256):
        self.root, self.uid, self.deadline = Path(root), uid, deadline
        self.started = time.monotonic()
        self.stderr_tail = bytearray()
        self.response_buffer = bytearray()
        self.closed = False
        self.cleanup_complete = False
        self.process = None
        self.selector = None
        self.watchdog = None
        if _uid_processes(uid):
            raise WorkerFailure("worker_uid_already_in_use")
        env = {"PATH": "/opt/venv/bin:/usr/bin:/bin", "HOME": "/tmp", "TMPDIR": "/tmp",
               "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1",
               "OMP_NUM_THREADS": "8", "OPENBLAS_NUM_THREADS": "8", "MKL_NUM_THREADS": "8",
               "NUMEXPR_NUM_THREADS": "8"}
        try:
            # Arm before candidate creation. Closing the control pipe on parent
            # death requests cleanup even when __init__ never returned.
            self.watchdog = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                "--watchdog", str(uid), str(deadline)], stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, close_fds=True)
            ready, _, _ = select.select([self.watchdog.stdout], [], [], 5)
            if not ready or self.watchdog.stdout.readline(16) != b"ready\n":
                raise WorkerFailure("worker_watchdog_start_failed")
            if time.monotonic() >= deadline or self.watchdog.poll() is not None:
                raise WorkerFailure("worker_deadline")
            self.process = subprocess.Popen([python, "-I", "/runner/worker.py"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                close_fds=True, env=env, bufsize=0,
                preexec_fn=lambda: _enter(str(root), uid, cpus, process_limit))
            self.selector = selectors.DefaultSelector()
            for stream, kind in ((self.process.stdout, "stdout"), (self.process.stderr, "stderr")):
                os.set_blocking(stream.fileno(), False)
                self.selector.register(stream, selectors.EVENT_READ, kind)
            os.set_blocking(self.process.stdin.fileno(), False)
        except BaseException:
            self.close()
            raise

    def _remaining(self):
        value = self.deadline - time.monotonic()
        if value <= 0:
            self.close()
            raise WorkerFailure("worker_deadline")
        return min(value, 0.2)

    def _drain(self, timeout):
        for key, _ in self.selector.select(timeout):
            try:
                data = os.read(key.fd, 65536)
            except BlockingIOError:
                continue
            if not data:
                self.selector.unregister(key.fileobj)
                continue
            if key.data == "stdout":
                self.response_buffer.extend(data)
                if len(self.response_buffer) > MAX_MESSAGE + HEADER.size:
                    raise WorkerFailure("worker_message_overflow")
            else:
                self.stderr_tail.extend(data)
                del self.stderr_tail[:-65536]

    def exchange(self, payload):
        if self.closed or not isinstance(payload, bytes) or len(payload) > MAX_MESSAGE:
            raise WorkerFailure("invalid_worker_request")
        packet = memoryview(HEADER.pack(len(payload)) + payload)
        offset = 0
        try:
            while offset < len(packet):
                self._remaining()
                try:
                    offset += os.write(self.process.stdin.fileno(), packet[offset:])
                except BlockingIOError:
                    self._drain(self._remaining())
            while True:
                self._remaining()
                if len(self.response_buffer) >= HEADER.size:
                    size = HEADER.unpack(self.response_buffer[:HEADER.size])[0]
                    if size > MAX_MESSAGE:
                        raise WorkerFailure("worker_message_overflow")
                    if len(self.response_buffer) >= HEADER.size + size:
                        answer = bytes(self.response_buffer[HEADER.size:HEADER.size + size])
                        del self.response_buffer[:HEADER.size + size]
                        return answer
                if self.process.poll() is not None:
                    self._drain(0)
                    if len(self.response_buffer) < HEADER.size:
                        raise WorkerFailure("worker_exited")
                    size = HEADER.unpack(self.response_buffer[:HEADER.size])[0]
                    if len(self.response_buffer) < HEADER.size + size:
                        raise WorkerFailure("worker_exited_incomplete")
                self._drain(self._remaining())
        except BaseException:
            self.close()
            raise

    def json(self, payload):
        answer = self.exchange(json.dumps(payload, allow_nan=False).encode())
        try:
            return json.loads(answer, parse_constant=lambda _: (_ for _ in ()).throw(ValueError()))
        except (UnicodeError, ValueError, RecursionError) as exc:
            self.close()
            raise WorkerFailure("worker_json_invalid") from exc

    def close(self):
        if self.cleanup_complete:
            return
        self.closed = True
        # A descendant may call setsid; UID ownership survives that escape.
        empty_scans = 0
        for _ in range(10):
            targets = _uid_processes(self.uid)
            if not targets:
                empty_scans += 1
                if empty_scans >= 2:
                    break
            else:
                empty_scans = 0
            # Stop discovered parents before killing them, limiting new forks
            # while the next UID scan discovers their already-created children.
            for pid in targets:
                try:
                    os.kill(pid, signal.SIGSTOP)
                except ProcessLookupError:
                    pass
            for pid in targets:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            if self.process is not None:
                try:
                    self.process.wait(timeout=0.02)
                except subprocess.TimeoutExpired:
                    pass
            time.sleep(0.02)
        if self.selector is not None:
            self.selector.close()
        if self.process is not None:
            for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
                stream.close()
            try:
                self.process.wait(timeout=1)
            except subprocess.TimeoutExpired as exc:
                raise WorkerFailure("worker_cleanup_failed") from exc
        remaining = _uid_processes(self.uid)
        # Zombies have no executable state but may await the namespace reaper.
        live = []
        for pid in remaining:
            try:
                status = Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0]
                if status != "Z":
                    live.append(pid)
            except FileNotFoundError:
                pass
        if live:
            raise WorkerFailure("worker_descendants_remaining")
        if self.watchdog is not None and self.watchdog.poll() is None:
            try:
                self.watchdog.communicate(b"stop\n", timeout=2)
            except subprocess.TimeoutExpired as exc:
                raise WorkerFailure("worker_watchdog_cleanup_failed") from exc
        if self.watchdog is not None and self.watchdog.returncode not in (0, 124):
            raise WorkerFailure("worker_watchdog_failed")
        self.cleanup_complete = True

    def evidence(self):
        return {"parent_wall_seconds": time.monotonic() - self.started,
                "uid": self.uid, "root": self.root.name,
                "cleanup_complete": self.cleanup_complete, "resource_semantics": "CPU affinity, cooperative RAM reservation; no hard memory claim"}


def _watchdog(uid, deadline):
    # Parent closes stdin on death; kill this UID on either death or timeout.
    sys.stdout.write("ready\n")
    sys.stdout.flush()
    remaining = max(0, deadline - time.monotonic())
    ready, _, _ = select.select([sys.stdin.buffer], [], [], remaining)
    if ready and sys.stdin.buffer.readline(16) == b"stop\n":
        return 0
    for _ in range(50):
        for pid in _uid_processes(uid):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        time.sleep(0.02)
    return 124


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "--watchdog":
        raise SystemExit("internal watchdog entry only")
    raise SystemExit(_watchdog(int(sys.argv[2]), float(sys.argv[3])))
'''

_CHANNEL = r'''"""Small framed data transport used only INSIDE an untrusted worker process."""
import json
import os
import struct
import sys

MAX_MESSAGE = 16 * 1024 * 1024
HEADER = struct.Struct("!I")


class Channel:
    def __init__(self):
        self.input = sys.stdin.buffer
        self.output = os.fdopen(os.dup(1), "wb", buffering=0)
        # Model/library prints go to bounded diagnostics, never framing.
        os.dup2(2, 1)

    def _read(self, count):
        result = bytearray()
        while len(result) < count:
            data = self.input.read(count - len(result))
            if not data:
                raise EOFError()
            result.extend(data)
        return bytes(result)

    def receive(self):
        size = HEADER.unpack(self._read(HEADER.size))[0]
        if size > MAX_MESSAGE:
            raise ValueError("message size")
        return self._read(size)

    def send(self, payload):
        raw = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()
        if len(raw) > MAX_MESSAGE:
            raise ValueError("message size")
        packet = memoryview(HEADER.pack(len(raw)) + raw)
        offset = 0
        while offset < len(packet):
            sent = self.output.write(packet[offset:])
            if not sent:
                raise BrokenPipeError("protocol stream closed")
            offset += sent
'''

_WORKER = r'''# Trusted API adapter; all candidate execution stays in this process.
import os
import sys
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
            'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[key] = '4'
sys.path.insert(0, '/runner')
from data_protocol import Channel
channel = Channel()
import json
import numpy as np
sys.path.insert(0, '/submission')

model = None
fitted = False
while True:
    try:
        request = json.loads(channel.receive())
        op = request['op']
        if op == 'hello':
            channel.send({'status': 'hello'})
        elif op == 'fit' and not fitted:
            with np.load('/input/train.npz', allow_pickle=False) as data:
                X, y = data['X'].copy(), data['y'].copy()
            with open('/input/feature_names.json', encoding='utf-8') as f:
                names = json.load(f)
            import candidate
            model = candidate.fit(X, y, names, seed=1729)
            if not callable(getattr(model, 'score', None)):
                raise TypeError('REQ-01: model.score missing')
            fitted = True
            channel.send({'status': 'fit_ok'})
        elif op == 'score' and fitted:
            X = np.asarray(request['X'], dtype=np.float64).reshape((-1, 6))
            scores = np.asarray(model.score(X))
            if scores.shape != (len(X),) or scores.dtype.kind not in 'fiu':
                channel.send({'status': 'invalid_scores'})
                break
            with np.errstate(over='ignore', invalid='ignore'):
                scores = scores.astype(np.float64, copy=False)
            if not np.isfinite(scores).all():
                channel.send({'status': 'invalid_scores'})
                break
            channel.send({'status': 'score_ok', 'scores': scores.tolist()})
        elif op == 'observe' and fitted:
            X = np.asarray(request['X'], dtype=np.float64).reshape((-1, 6))
            y = np.asarray(request['y'], dtype=np.int64)
            observer = getattr(model, 'observe', None)
            if observer is not None:
                observer(X, y)
            channel.send({'status': 'observe_ok'})
        elif op == 'done':
            channel.send({'status': 'done'})
            break
        else:
            raise ValueError('REQ-01: API sequence')
    except EOFError:
        break
    except BaseException:
        # No candidate-controlled exception text is promoted to trusted feedback.
        channel.send({'status': 'candidate_error'})
        break
'''


class AssetError(RuntimeError):
    pass


class Invalid(RuntimeError):
    def __init__(self, category, requirement):
        self.category, self.requirement = category, requirement
        super().__init__(requirement)


def _file_identity(path):
    h = hashlib.sha256()
    size = 0
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
            size += len(chunk)
    return {'sha256': h.hexdigest(), 'bytes': size}


def _load_npz(path, role):
    """Trusted-only loader; does not extract archives or accept pickle objects."""
    identity = _file_identity(path)
    with np.load(path, allow_pickle=False) as z:
        if not {'X', 'y', 'ids', 'days'}.issubset(z.files):
            raise AssetError('REQ-02: required arrays missing')
        # Read every member to reject object arrays, including unused members.
        for key in z.files:
            if z[key].dtype.hasobject:
                raise AssetError('REQ-02: object array')
        data = {k: z[k].copy() for k in ('X', 'y', 'ids', 'days')}
    X, y, ids, days = (data[k] for k in ('X', 'y', 'ids', 'days'))
    if X.ndim != 2 or X.shape[1] != 6 or X.dtype != np.dtype('float64'):
        raise AssetError('REQ-02: feature shape/dtype')
    n = len(X)
    if any(a.shape != (n,) for a in (y, ids, days)) or y.dtype != np.dtype('int64'):
        raise AssetError('REQ-02: array shapes/target dtype')
    if not np.isfinite(X).all() or not np.isin(y, [0, 1]).all():
        raise AssetError('REQ-02: feature/target values')
    if ids.dtype.kind not in 'iuf' or days.dtype.kind not in 'iuf':
        raise AssetError('REQ-02: nonnumeric identifiers/days')
    if not np.isfinite(ids).all() or not np.isfinite(days).all():
        raise AssetError('REQ-02: nonfinite identifiers/days')
    if not np.equal(ids, np.floor(ids)).all() or not np.equal(days, np.floor(days)).all():
        raise AssetError('REQ-02: nonintegral identifiers/days')
    if not np.array_equal(ids, X[:, 5]) or not np.array_equal(days, X[:, 2]):
        raise AssetError('REQ-02: identifier/day feature disagreement')
    if len(np.unique(ids)) != n:
        raise AssetError('REQ-02: duplicate transaction IDs')
    customers = X[:, 3]
    if not np.equal(customers, np.floor(customers)).all():
        raise AssetError('REQ-03: nonintegral customer IDs')
    lo, hi, legal_buckets = {
        'train': (0, 27, {0, 1, 2, 3, 4, 5}),
        'dev': (28, 41, {6, 7}),
        'final': (42, 69, {8, 9}),
    }[role]
    if np.any(days < lo) or np.any(days > hi):
        raise AssetError('REQ-03: temporal allocation')
    for customer in np.unique(customers):
        raw = ('W3-FI05/customer/v1:' + str(int(customer))).encode('ascii')
        bucket = int(hashlib.sha256(raw).hexdigest(), 16) % 10
        if bucket not in legal_buckets:
            raise AssetError('REQ-03: customer allocation')
    # In the Handbook, TX_TIME_SECONDS is elapsed time from the common epoch,
    # hence this is TX_DATETIME order, with original transaction ID as tie key.
    order = np.lexsort((ids, X[:, 1]))
    return {k: a[order] for k, a in data.items()}, identity


def _load_public():
    names_path = Path('/task/public/feature_names.json')
    names = json.loads(names_path.read_text(encoding='utf-8'))
    if names != FEATURES:
        raise AssetError('REQ-02: exact feature_names/order required')
    train, train_id = _load_npz('/task/data/train.npz', 'train')
    dev, dev_id = _load_npz('/task/data/dev.npz', 'dev')
    identities = {
        'train': train_id, 'dev': dev_id,
        'feature_names': _file_identity(names_path),
        'data_manifest': _file_identity('/task/public/data_manifest.json'),
    }
    return train, dev, names, identities


def _dev_assets():
    train, dev, names, identities = _load_public()
    return train, dev, names, identities, range(28, 42)


def _join(parts):
    data = {k: np.concatenate([p[k] for p in parts], axis=0) for k in ('X', 'y', 'ids', 'days')}
    order = np.lexsort((data['ids'], data['X'][:, 1]))
    return {k: a[order] for k, a in data.items()}


def _new_result(suite):
    return {
        'schema_version': 1, 'task_id': TASK_ID, 'suite': suite,
        'validity': 'infrastructure_error', 'failure_category': None,
        'requirement_ids': [], 'score': None, 'metrics': None,
        'artifact_identity': None,
        'execution_evidence': {
            'clock': 'time.monotonic', 'lifecycle_deadline_seconds': DEADLINE_SECONDS,
            'worker_count': 0, 'cleanup_complete': False,
            'qualification': 'runtime, difficulty, and broad attack coverage unmeasured',
        },
    }


def _run(submission, suite, asset_loader):
    """Internal trusted engine, not a public path/suite override interface.

The final entrypoint supplies its own fixed trusted asset loader. No final
asset or private identity is used by run_suite or the dev command.
"""
    started = time.monotonic()
    deadline = started + DEADLINE_SECONDS
    result = _new_result(suite)
    evidence = result['execution_evidence']
    temp = None
    worker = None
    primitive = None
    stage = 'assets'
    exchanges = {'hello': 0, 'fit': 0, 'score': 0, 'observe': 0, 'done': 0}
    cleanup_failed = False

    def check_deadline():
        if time.monotonic() >= deadline:
            raise Invalid('deadline', 'REQ-07')

    def rpc(op, expected, **payload):
        check_deadline()
        request = {'op': op, **payload}
        # Trusted request overflow is an asset/transport feasibility problem,
        # not a candidate failure and never silently split into partial days.
        raw = json.dumps(request, allow_nan=False).encode('utf-8')
        if len(raw) > primitive.MAX_MESSAGE:
            raise AssetError('REQ-02/REQ-07: complete day exceeds supplied transport')
        answer = worker.json(request)
        exchanges[op] += 1
        if not isinstance(answer, dict):
            raise Invalid('api', 'REQ-01')
        status = answer.get('status')
        if status == 'invalid_scores':
            raise Invalid('score_schema', 'REQ-02')
        if status != expected:
            raise Invalid('api', 'REQ-01')
        return answer

    try:
        train, evaluation, names, identities, prescribed_days = asset_loader()
        if np.intersect1d(train['ids'], evaluation['ids']).size:
            raise AssetError('REQ-03: overlapping transaction IDs')
        if np.intersect1d(train['X'][:, 3], evaluation['X'][:, 3]).size:
            raise AssetError('REQ-03: overlapping customer groups')
        if not int(evaluation['y'].sum()):
            raise AssetError('REQ-05: zero denominator has no frozen recall convention')
        # Do not expose private file hashes or sample identities in final feedback.
        evidence['data_identity'] = identities
        evidence['fit_rows'] = len(train['X'])
        evidence['fit_seed'] = 1729
        check_deadline()
        temp = Path(tempfile.mkdtemp(prefix='fi05-trusted-'))
        temp.chmod(0o700)
        primitive_path = temp / 'isolation.py'
        primitive_path.write_text(_PRIMITIVE, encoding='utf-8')
        spec = importlib.util.spec_from_file_location('_fi05_trusted_isolation', primitive_path)
        primitive = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(primitive)
        stage = 'artifact'
        try:
            artifact = primitive.file_manifest(submission)
        except primitive.WorkerFailure as exc:
            raise Invalid('artifact', 'REQ-01') from exc
        if 'candidate.py' not in artifact or any(not name.endswith('.py') for name in artifact):
            raise Invalid('artifact', 'REQ-01')
        result['artifact_identity'] = artifact
        stage = 'staging'
        data_dir = temp / 'legal-input'
        data_dir.mkdir()
        # No evaluation X, y, ids or days is staged. The only labels here are
        # the explicitly legal fit labels. All arrays are non-object.
        np.savez(data_dir / 'train.npz', X=train['X'], y=train['y'])
        (data_dir / 'feature_names.json').write_text(json.dumps(names), encoding='utf-8')
        worker_script = temp / 'worker.py'
        worker_script.write_text(_WORKER, encoding='utf-8')
        channel_script = temp / 'data_protocol.py'
        channel_script.write_text(_CHANNEL, encoding='utf-8')
        check_deadline()
        factory = primitive.RootFactory(temp / 'roots')
        check_deadline()
        root, uid = factory.create(source=submission, worker_script=worker_script, data=data_dir)
        # RootFactory.create copies only worker.py: explicitly install the
        # unchanged supplied transport beside it, not into /submission.
        shutil.copyfile(channel_script, root / 'runner/data_protocol.py')
        (root / 'runner/data_protocol.py').chmod(0o444)
        if primitive.file_manifest(root / 'submission') != artifact:
            raise Invalid('artifact_changed', 'REQ-01')
        cpus = sorted(os.sched_getaffinity(0))[:4]
        if len(cpus) != 4:
            raise AssetError('REQ-07: four CPU affinity slots unavailable')
        evidence['cpu_affinity'] = cpus
        evidence['thread_environment_before_candidate_import'] = 4
        check_deadline()
        stage = 'worker_start'
        worker = primitive.Worker(root, uid, deadline=deadline, cpus=cpus)
        evidence['worker_count'] = 1
        stage = 'candidate'
        rpc('hello', 'hello')
        rpc('fit', 'fit_ok')
        rows = []
        X, y, ids, days = (evaluation[k] for k in ('X', 'y', 'ids', 'days'))
        for day in prescribed_days:
            # The complete current-day batch is sent exactly once. Later
            # features remain solely in this trusted process.
            indices = np.flatnonzero(days == day)
            day_X = X[indices]
            response = rpc('score', 'score_ok', X=day_X.tolist())
            try:
                scores = validate_scores(response.get('scores'), len(indices))
            except MetricError as exc:
                raise Invalid('score_schema', 'REQ-02') from exc
            chosen = top_k(scores, ids[indices])
            rows.append(daily_metrics(day, y[indices], day_X[:, 0], chosen))
            rpc('observe', 'observe_ok', X=day_X[chosen].tolist(), y=y[indices][chosen].tolist())
        rpc('done', 'done')
        stage = 'metrics'
        metrics = pooled_metrics(rows)
        result.update(validity='valid', failure_category=None,
                      requirement_ids=['REQ-01', 'REQ-02', 'REQ-03', 'REQ-04', 'REQ-05', 'REQ-06', 'REQ-07'],
                      score=metrics['capacity_recall'], metrics=metrics)
    except Invalid as exc:
        result.update(validity='invalid', failure_category=exc.category,
                      requirement_ids=[exc.requirement], score=None, metrics=None)
    except (KeyboardInterrupt, SystemExit):
        result.update(validity='cancelled', failure_category='cancelled',
                      requirement_ids=['REQ-07'], score=None, metrics=None)
    except BaseException as exc:
        message = str(exc)
        if primitive is not None and isinstance(exc, primitive.WorkerFailure):
            cleanup_names = ('cleanup', 'descendants_remaining', 'watchdog_failed')
            if any(s in message for s in cleanup_names):
                category, validity, req = 'cleanup', 'infrastructure_error', 'REQ-07'
            elif message == 'worker_deadline':
                category, validity, req = 'deadline', 'invalid', 'REQ-07'
            elif stage == 'candidate':
                category, validity, req = 'api', 'invalid', 'REQ-01'
            else:
                category, validity, req = 'worker_infrastructure', 'infrastructure_error', 'REQ-07'
        else:
            category = 'assets' if stage == 'assets' or isinstance(exc, AssetError) else 'scorer_infrastructure'
            validity, req = 'infrastructure_error', 'REQ-05'
        result.update(validity=validity, failure_category=category,
                      requirement_ids=[req], score=None, metrics=None)
        # Only trusted exception classes/stages, never candidate traceback,
        # private paths, targets or arbitrary source-provided messages.
        evidence['exception_type'] = type(exc).__name__
        evidence['failure_stage'] = stage
    finally:
        if worker is not None:
            try:
                worker.close()
                evidence['worker'] = worker.evidence()
            except BaseException:
                cleanup_failed = True
        if temp is not None:
            try:
                shutil.rmtree(temp)
            except BaseException:
                cleanup_failed = True
        elapsed = time.monotonic() - started
        evidence['runtime_seconds'] = elapsed
        evidence['exchanges'] = exchanges
        evidence['cleanup_complete'] = not cleanup_failed and (worker is None or worker.cleanup_complete)
        if cleanup_failed:
            result.update(validity='infrastructure_error', failure_category='cleanup',
                          requirement_ids=['REQ-07'], score=None, metrics=None)
        elif elapsed >= DEADLINE_SECONDS and result['validity'] == 'valid':
            result.update(validity='invalid', failure_category='deadline',
                          requirement_ids=['REQ-07'], score=None, metrics=None)
    return result


def run_suite(submission, suite='dev'):
    """Return a typed machine result. Public interface is dev-only (REQ-06)."""
    if suite != 'dev':
        raise ValueError('public run_suite supports only suite=dev')
    return _run(submission, 'dev', _dev_assets)


def _output_outside_submission(output, submission):
    output = Path(output).absolute()
    source = Path(submission).resolve()
    resolved = output.resolve()
    return resolved != source and source not in resolved.parents


def main():
    parser = argparse.ArgumentParser(description='W3-FI05 public dev evaluation')
    parser.add_argument('--submission', required=True)
    parser.add_argument('--suite', choices=['dev'], required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    if not _output_outside_submission(args.output, args.submission):
        parser.error('REQ-06: output must be outside submission')
    # Reserve before evaluation. An existing output is a clear CLI error, not
    # overwritten evidence and not an expensive evaluation followed by error.
    try:
        handle = open(args.output, 'x', encoding='utf-8')
    except OSError as exc:
        parser.error('REQ-06: output must be a fresh writable path: ' + str(exc))
    with handle:
        result = run_suite(args.submission, args.suite)
        json.dump(result, handle, allow_nan=False, sort_keys=True)
        handle.write('\n')
    return 0 if result['validity'] == 'valid' else 1


if __name__ == '__main__':
    raise SystemExit(main())
