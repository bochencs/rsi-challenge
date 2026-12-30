"""Public-data development transport only; never suitable for final scoring."""
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import time
import numpy as np
from fi02_core import CandidateError


class DevFactory:
    def __init__(self, candidate):
        self.candidate = Path(candidate).resolve()
        self.elapsed = 0.0
        self.limit = 900.0

    def open(self, assets, seed):
        return DevWorker(self, assets, seed)


class DevWorker:
    def __init__(self, factory, assets, seed):
        self.factory = factory
        self.dimension = len(assets)
        self.process = None
        start = time.monotonic()
        try:
            self.process = subprocess.Popen(
                [sys.executable, str(Path(__file__).with_name('fi02_worker.py'))],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                cwd=factory.candidate, start_new_session=True, close_fds=True, bufsize=0,
                env={'PATH': '/usr/local/bin:/usr/bin:/bin', 'LANG': 'C.UTF-8',
                     'PYTHONDONTWRITEBYTECODE': '1', 'OPENBLAS_NUM_THREADS': '1',
                     'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'})
            os.set_blocking(self.process.stdin.fileno(), False)
            os.set_blocking(self.process.stdout.fileno(), False)
        finally:
            factory.elapsed += time.monotonic() - start
        try:
            self.request(dict(op='init', candidate=str(factory.candidate), asset_ids=assets, seed=seed))
        except BaseException:
            self.close()
            raise

    def request(self, message):
        start = time.monotonic()
        deadline = start + self.factory.limit - self.factory.elapsed
        payload = (json.dumps(message, allow_nan=False, separators=(',', ':')) + '\n').encode()
        sent = 0
        received = bytearray()
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise CandidateError('candidate_timeout', 'REQ-06')
                readable, writable, _ = select.select(
                    [self.process.stdout.fileno()],
                    [self.process.stdin.fileno()] if sent < len(payload) else [], [], remaining)
                if writable:
                    try:
                        sent += os.write(self.process.stdin.fileno(), payload[sent:])
                    except BlockingIOError:
                        pass
                if readable:
                    try:
                        chunk = os.read(self.process.stdout.fileno(), 65536)
                    except BlockingIOError:
                        continue
                    if not chunk:
                        raise CandidateError('candidate_missing_response', 'REQ-06')
                    received.extend(chunk)
                    if len(received) > 2097152:
                        raise CandidateError('candidate_protocol', 'REQ-06')
                    if b'\n' in received:
                        first, tail = received.split(b'\n', 1)
                        if tail.strip():
                            raise CandidateError('candidate_protocol', 'REQ-06')
                        def reject_constant(_):
                            raise ValueError('nonfinite JSON constant')
                        response = json.loads(first, parse_constant=reject_constant)
                        if not isinstance(response, dict) or response.get('ok') is not True:
                            raise CandidateError('candidate_exception_or_output', 'REQ-06')
                        return response
        except CandidateError:
            raise
        except (OSError, ValueError, TypeError) as exc:
            raise CandidateError('candidate_protocol', 'REQ-06') from exc
        finally:
            self.factory.elapsed += time.monotonic() - start

    def step(self, origin, records):
        response = self.request(dict(op='step', origin=origin, records=records))
        try:
            if response.get('dtype') != 'float64':
                raise ValueError('dtype')
            values = response['matrix']
            if (not isinstance(values, list) or len(values) != self.dimension
                    or any(not isinstance(row, list) or len(row) != self.dimension for row in values)
                    or any(type(v) not in (float, int) for row in values for v in row)):
                raise ValueError('matrix encoding')
            return np.array(values, dtype=np.float64)
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            raise CandidateError('output_encoding', 'REQ-04') from exc

    def close(self):
        if self.process is None:
            return
        start = time.monotonic()
        try:
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.process.wait(timeout=5)
            self.process.stdin.close()
            self.process.stdout.close()
        finally:
            self.process = None
            self.factory.elapsed += time.monotonic() - start
        if self.factory.elapsed > self.factory.limit:
            raise CandidateError('candidate_timeout', 'REQ-06')
