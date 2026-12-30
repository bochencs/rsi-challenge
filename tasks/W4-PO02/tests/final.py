"""Trusted final entry point. REQ-05/06/07/08.

Scaffold obligations: /tests/public is a pristine copy of public evaluator,
scorer, engine and train.jsonl; /tests/model is the locked model;
/tests/private/final.jsonl is not present in the agent image. Only the
submission directory is candidate-controlled. No candidate Python is run.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace


def atomic_json(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(document, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--submission', default='/submission')
    args = parser.parse_args()
    started = time.perf_counter()
    logs = Path('/logs/verifier')
    logs.mkdir(parents=True, exist_ok=True)
    reward_path = logs / 'reward.json'
    # A previous result cannot survive a failed or cancelled new invocation.
    reward_path.unlink(missing_ok=True)
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['HF_DATASETS_OFFLINE'] = '1'
    trusted_root = Path('/tests/public')
    try:
        evaluator = trusted_root / 'evaluate.py'
        if not evaluator.is_file() or evaluator.is_symlink():
            raise RuntimeError('trusted_evaluator_missing')
        # Under -I neither cwd nor PYTHONPATH contributes candidate imports.
        sys.path.insert(0, str(trusted_root))
        spec = importlib.util.spec_from_file_location('_w4_po02_final_evaluator', evaluator)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        configuration = SimpleNamespace(
            submission=args.submission, suite='final',
            train=str(trusted_root / 'train.jsonl'),
            evaluation_data='/tests/private/final.jsonl', model='/tests/model')
        result = module.run(configuration)
        if result['execution_scope']['suite'] != 'final' or result['rows'] != 128:
            raise RuntimeError('trusted_result_schema')
    except Exception as exc:
        result = {
            'validity': None, 'failure_category': 'infrastructure',
            'native_metric': {'name': 'numeric_answer_accuracy', 'value': None,
                              'unit': 'fraction', 'direction': 'maximize',
                              'aggregation': 'arithmetic_mean_over_all_prescribed_rows'},
            'reward': None, 'rows': 128,
            'elapsed_seconds': time.perf_counter() - started,
            'artifact_hash': None,
            'execution_scope': {'suite': 'final', 'candidate_execution': 'none',
                                'submission_type': 'data_only_schedule',
                                'requirements': ['REQ-05', 'REQ-06', 'REQ-07', 'REQ-08']},
            'failure_code': 'trusted_final_setup', 'exception_type': type(exc).__name__}
    atomic_json(logs / 'result.json', result)
    successful = (result['validity'] is True and result['failure_category'] is None
                  and isinstance(result['reward'], (int, float))
                  and 0 <= result['reward'] <= 1
                  and result['native_metric']['value'] == result['reward'])
    if successful:
        # Only trusted final code writes this channel. Zero accuracy is a
        # successful, valid measurement and is written without modification.
        atomic_json(reward_path, {"reward": result["reward"]})
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0 if successful else 2


if __name__ == '__main__':
    raise SystemExit(main())
