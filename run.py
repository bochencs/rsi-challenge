"""Run one task or a group of tasks with Harbor and local Docker."""
import argparse
from datetime import datetime, timezone
import json
import math
import shlex
import subprocess
import tomllib

from prepare import CATALOG, ROOT, prepare


def gpu_available():
    probe = subprocess.run(
        ['docker', 'run', '--rm', '--network', 'none', '--gpus', '1',
         'python:3.11-slim-bookworm', 'nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
        capture_output=True, text=True)
    if probe.returncode:
        if any(marker in probe.stderr.lower() for marker in (
                'could not select device driver', 'nvidia-container-cli', 'nvidia-smi: not found',
                'no devices were found', 'exec: "nvidia-smi"', 'unsatisfied condition: cuda')):
            return False
        raise SystemExit(probe.stderr or 'Docker GPU probe failed')
    devices = probe.stdout.strip().splitlines()
    return len(devices) == 1 and any(g in devices[0].upper() for g in ('H100', 'RTX PRO 6000'))


def main():
    groups = {'C6', 'ID11', 'OOD7', 'P20', 'P3', 'CPU', 'GPU', 'OPEN', 'CONSTRAINED', 'ALL'}
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
        usage='python run.py TASK_OR_GROUP [options] [Harbor options]')
    parser.add_argument('target', type=str.upper, help='Task ID or '+', '.join(sorted(groups)))
    parser.add_argument('-a', '--agent', default='codex')
    parser.add_argument('-m', '--model')
    parser.add_argument('-k', '--samples', type=int, default=1, help='Trials per task')
    parser.add_argument('--seconds', type=int, help='Agent time per trial, excluding setup and grading')
    parser.add_argument('--effort', choices=('low', 'medium', 'high', 'xhigh'))
    parser.add_argument('--turns', type=int, help='Claude Code agent turns per trial')
    parser.add_argument('--budget-usd', type=float, help='Claude Code spending cap per trial')
    parser.add_argument('--dry-run', action='store_true', help='Print commands without setup or execution')
    args, extra = parser.parse_known_args()
    if args.target not in groups and args.target not in CATALOG:
        parser.error(f'Unknown task or group: {args.target}')
    if not args.model and args.agent != 'nop':
        parser.error('Supply -m PROVIDER/MODEL or use -a nop for a starter check')
    if any(n is not None and (not math.isfinite(n) or n <= 0)
           for n in (args.samples, args.seconds, args.turns, args.budget_usd)):
        parser.error('Samples, time, turns and budget must be positive')
    if (args.turns or args.budget_usd) and args.agent != 'claude-code':
        parser.error('--turns and --budget-usd require -a claude-code')
    options = ['-a', args.agent, '-k', str(args.samples), '-n', '1']
    if args.model:
        options.extend(['-m', args.model])
    if args.effort:
        options.extend(['--effort', args.effort])
    if args.turns:
        options.extend(['--ak', f'max_turns={args.turns}'])
    if args.budget_usd:
        options.extend(['--ak', 'max_budget_usd=' + json.dumps(str(args.budget_usd))])
    setup_hosts = {
        'codex': ['deb.debian.org', 'raw.githubusercontent.com', 'github.com', 'codeload.github.com',
                  'nodejs.org', 'registry.npmjs.org'],
        'claude-code': ['deb.debian.org', 'downloads.claude.ai', 'storage.googleapis.com'],
    }
    for host in setup_hosts.get(args.agent, []):
        options.extend(['--allow-environment-host', host])

    selected = {}
    for task_id, record in CATALOG.items():
        task = ROOT / 'tasks' / task_id
        config = tomllib.loads((task / 'task.toml').read_text())
        hardware = 'GPU' if config['environment']['gpus'] else 'CPU'
        if args.target in [task_id, *record['cohorts'], record['scope'].upper(), hardware, 'ALL']:
            selected[task_id] = config
    print(f'{len(selected)} tasks × {args.samples} trial(s)', flush=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S-%f')
    cpu_ready = False
    has_gpu = None
    for index, (task_id, config) in enumerate(selected.items(), 1):
        task = ROOT / 'tasks' / task_id
        timeout = config['agent']['timeout_sec']
        job = f'{task_id}-{stamp}'
        command = ['harbor', 'run', '-p', str(task), '--env', 'docker', '--job-name', job, *options]
        if args.seconds:
            command.extend(['--agent-timeout-multiplier', str(args.seconds / timeout)])
        command.extend(extra)
        print(f'[{index}/{len(selected)}] {task_id}  {args.seconds or int(timeout)} s  jobs/{job}', flush=True)
        if args.dry_run:
            print(shlex.join(command))
            continue
        if config['environment']['gpus']:
            if has_gpu is None:
                has_gpu = gpu_available()
            if not has_gpu:
                print(f'SKIPPED {task_id} requires one H100 or RTX PRO 6000', flush=True)
                continue
        elif not cpu_ready:
            subprocess.run(['docker', 'build', '-t', 'rsi-cpu-ml-v1', ROOT / 'runtime/cpu'], check=True)
            cpu_ready = True
        prepare(task_id)
        if task_id == 'W2-SY09':
            subprocess.run(['docker', 'build', '-t', 'rsi-challenge-w2-sy09-environment',
                            task / 'environment'], check=True)
        subprocess.run(command, check=True)


if __name__ == '__main__':
    main()
