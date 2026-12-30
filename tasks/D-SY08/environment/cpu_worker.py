"""CPU verifier worker boundary: chroot, separate UID, clean files and data-only IPC.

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

MAX_MESSAGE = 8 * 1024 * 1024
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
               "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1", "PYTHONHASHSEED": "0",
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
            self.process = subprocess.Popen([python, "-P", "-s", "/runner/worker.py"],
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
