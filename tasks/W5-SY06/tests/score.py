"""Trusted final adapter. Never imports submitted source into this process."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time


def sha256(path):
    try:
        h = hashlib.sha256()
        with open(path, 'rb') as f:
            for block in iter(lambda: f.read(1024 * 1024), b''):
                h.update(block)
        return h.hexdigest()
    except OSError:
        return None


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument('--candidate', default='/submission/candidate.py')
    parser.add_argument('--output', default='/logs/verifier/result.json')
    args = parser.parse_args()
    candidate = Path(args.candidate).resolve()
    evaluator = here / 'runtime' / 'evaluate.py'
    manifest = here / 'private_cases.json'
    result = {'task_id': 'W5-SY06', 'validity': None,
              'failure_category': 'infrastructure', 'metrics': None,
              'isolated': False, 'formal_reward_eligible': False,
              'artifact_identity': {'candidate_sha256': sha256(candidate)},
              'execution_evidence': []}
    started = time.perf_counter()
    try:
        if not evaluator.is_file() or not manifest.is_file():
            raise FileNotFoundError('trusted evaluator or private manifest missing')
        with tempfile.TemporaryDirectory(prefix='checkpoint-final-') as work:
            output = Path(work) / 'result.json'
            command = [sys.executable, str(evaluator), '--candidate', str(candidate),
                       '--manifest', str(manifest), '--budget-seconds', '1130',
                       '--output', str(output), '--workspace', work]
            with tempfile.TemporaryFile() as log:
                p = subprocess.Popen(command, stdout=log, stderr=log, start_new_session=True)
                try:
                    p.wait(timeout=1170)
                finally:
                    try:
                        os.killpg(p.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    p.wait()
            if p.returncode != 0 or not output.is_file():
                raise RuntimeError('trusted evaluator failed')
            result = json.loads(output.read_text())
            result['execution_evidence'].append({'action': 'final_evaluator',
                'exit_code': p.returncode, 'process_wall_seconds': time.perf_counter() - started})
    except KeyboardInterrupt:
        result.update(validity=None, metrics=None, failure_category='cancelled')
    except Exception:
        result.update(validity=None, metrics=None, failure_category='infrastructure',
                      failure='R6_resources: final evaluation unavailable or incomplete')
    # Conventional Harbor JSON adapter; all reward writes occur in this parent.
    # A real valid native score is retained even though this executor is unqualified.
    if result['validity'] is True:
        reward = result['metrics']['checkpoint_efficiency_geomean']
    elif result['validity'] is False:
        reward = 0.0
    else:
        reward = None
    result['reward'] = reward
    result['isolated'] = False
    result['formal_reward_eligible'] = False
    result['data_split'] = 'private_final'
    destination = Path(args.output).resolve().parent
    destination.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    temporary = destination / 'reward.json.tmp'
    with open(temporary, 'w') as f:
        json.dump(result, f, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, destination / 'reward.json')
    fd = os.open(destination, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    print(json.dumps({'task_id': result['task_id'], 'validity': result['validity'],
                      'failure_category': result['failure_category'], 'reward': reward,
                      'isolated': False, 'formal_reward_eligible': False}, allow_nan=False))


if __name__ == '__main__':
    main()
