#!/usr/bin/env python3
"""Execute the frozen private numerical suite and export its native metric.

This draft reuses the independently authored evaluator in a subprocess. It is
not a qualified hostile-code boundary; that limitation is explicit in results.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, allow_nan=False, indent=2) + '\n')
    temporary.replace(path)


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate', type=Path, default=Path('/submission/kernels.py'))
    parser.add_argument('--manifest', type=Path, default=here / 'private_cases.json')
    parser.add_argument('--evaluator', type=Path, default=here / 'runtime/evaluate.py')
    parser.add_argument('--output', type=Path, default=Path('/logs/verifier'))
    parser.add_argument('--timeout', type=int, default=1740)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result = {'task_id': 'W3-SY11', 'status': 'infrastructure_error',
              'validity': None, 'score': None, 'reward': None,
              'mode': 'private_machine_evaluation', 'formal_reward_eligible': False,
              'execution_evidence': {'executor': 'separate_evaluator_process',
                  'gpu_isolation_qualified': False,
                  'integrity_limitation': 'Candidate and numerical evaluator share a process; hostile monkeypatching, hidden-manifest access, memory and clock integrity are not isolated.',
                  'candidate_executed': False}}
    started = time.monotonic()
    try:
        if not args.evaluator.is_file() or not args.manifest.is_file():
            raise FileNotFoundError('Frozen evaluator or private manifest missing')
        manifest = json.loads(args.manifest.read_text())
        if manifest.get('split') != 'private':
            raise ValueError('Private scoring requires the frozen private manifest')
        if not args.candidate.is_file():
            result.update(status='invalid', validity=False, failure_category='missing_artifact')
        else:
            result['artifact_sha256'] = hashlib.sha256(args.candidate.read_bytes()).hexdigest()
            result['private_manifest_sha256'] = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
            argv = [sys.executable, '-B', str(args.evaluator), '--author-check',
                    '--candidate', str(args.candidate.resolve()), '--manifest', str(args.manifest.resolve())]
            with (args.output / 'evaluator.stdout').open('w') as stdout, (args.output / 'evaluator.stderr').open('w') as stderr:
                process = subprocess.Popen(argv, stdout=stdout, stderr=stderr, start_new_session=True)
                try:
                    code = process.wait(timeout=args.timeout)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                    raise TimeoutError('Private evaluator exceeded the verifier budget')
            result['execution_evidence'].update(returncode=code)
            lines = (args.output / 'evaluator.stdout').read_text().splitlines()
            report = json.loads(lines[-1]) if lines else None
            if not isinstance(report, dict) or report.get('task_id') != 'W3-SY11':
                raise ValueError('Evaluator produced no machine result')
            atomic_json(args.output / 'evaluator-result.json', report)
            result.update(status=report['status'], validity=report.get('validity'),
                          failure_category=report.get('failure_category'),
                          metrics=report.get('metrics'), requirements=report.get('requirements', []))
            result['execution_evidence']['numerical_evaluator'] = report.get('execution_evidence')
            result['execution_evidence']['candidate_executed'] = report.get('execution_evidence', {}).get('candidate_executed', False)
            if report['status'] == 'valid' and report.get('validity') is True:
                value = report['metrics']['geomean_speedup']
                if not isinstance(value, (float, int)) or value <= 0:
                    raise ValueError('Invalid native speedup')
                result.update(score=float(value), reward=float(value), failure_category=None)
    except Exception as exc:
        result.update(status='infrastructure_error', validity=None, score=None,
                      reward=None, failure_category=type(exc).__name__, message=str(exc))
    result['execution_evidence']['parent_wall_seconds'] = time.monotonic() - started
    atomic_json(args.output / 'result.json', result)
    atomic_json(args.output / 'reward.json', {'reward': result['reward']})
    print(json.dumps(result, allow_nan=False, separators=(',', ':')))
    return 0 if result['status'] in ('valid', 'invalid') else 2


if __name__ == '__main__':
    raise SystemExit(main())
