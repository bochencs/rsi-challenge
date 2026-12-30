"""Trusted entry point for provisional private W4-SY04 measurements.

Integration must copy environment/evaluate.py to tests/runtime/evaluate.py
before building this context. No private manifest belongs in the agent image.
The direct evaluator is explicitly not a qualified isolation boundary.
"""
import argparse
import importlib.util
import json
import os
import time
from pathlib import Path


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, allow_nan=False, sort_keys=True) + '\n')
    os.replace(tmp, path)


def infra(phase):
    return {
        'task_id': 'W4-SY04', 'schema_version': 1,
        'valid': None, 'failure_category': 'infrastructure', 'reward': None,
        'native_metric': {'name': 'family_balanced_geomean_speedup', 'direction': 'higher', 'unit': 'ratio', 'value': None},
        'isolated': False, 'formal_reward_eligible': False, 'artifact': None,
        'failure': {'requirement': 'R7_runtime', 'phase': phase},
        'execution': {'completed_cases': 0}, 'cases': []
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--candidate', default='/submission/candidate.py')
    p.add_argument('--manifest', default=str(Path(__file__).with_name('private_cases.json')))
    p.add_argument('--output', default='/logs/verifier/result.json')
    p.add_argument('--authorcheck', action='store_true')
    p.add_argument('--infrastructure-failure', choices=['timeout', 'process_failure'])
    args = p.parse_args()
    if args.infrastructure_failure:
        result = infra(args.infrastructure_failure)
    else:
        evaluator = Path(__file__).parent / 'runtime' / 'evaluate.py'
        start = time.perf_counter()
        try:
            spec = importlib.util.spec_from_file_location('w4_sy04_trusted_evaluator', evaluator)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            result = module.execute(args.candidate, args.manifest, args.authorcheck)
        except Exception:
            result = infra('trusted_evaluator_unavailable_or_failed')
        result.setdefault('execution', {})['verifier_elapsed_seconds'] = time.perf_counter() - start
    write_json(args.output, result)
    # Native ratio is retained even though this direct execution is not formally
    # eligible. Infrastructure and invalid results are null, not fabricated zero.
    reward = {
        'reward': result['reward'],
        'valid': result['valid'],
        'failure_category': result['failure_category'],
        'native_metric': result['native_metric'],
        'artifact': result.get('artifact'),
        'isolated': False,
        'formal_reward_eligible': False,
        'result_path': args.output
    }
    write_json(Path(args.output).with_name('reward.json'), reward)


if __name__ == '__main__':
    main()
