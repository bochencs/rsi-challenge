"""REQ-04,06,07: single-step trusted final verifier, numeric artifacts only.

The host must stage a pristine scoring.py at /tests/public/scoring.py. Never
copy it from the candidate-writable /task tree at verification time. The host
also owns /tests/model, /tests/private and /logs/verifier. This file does not
claim that a separate container alone supplies those integrity properties.
"""
import importlib.util
import json
import os
from pathlib import Path
import time

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'


def fallback_write(path, result):
    temporary = path.with_name(path.name + '.trusted-tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(result, stream, allow_nan=False, sort_keys=True)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def main():
    started = time.perf_counter()
    log_dir = Path('/logs/verifier')
    log_dir.mkdir(parents=True, exist_ok=True)
    reward_path = log_dir / 'reward.json'
    # A previous/forged receipt is not evidence of this execution.
    reward_path.unlink(missing_ok=True)
    result = None
    writer = fallback_write
    try:
        scorer_path = Path('/tests/public/scoring.py')
        spec = importlib.util.spec_from_file_location('trusted_final_scoring', scorer_path)
        if spec is None or spec.loader is None:
            raise ImportError('missing pristine scorer')
        scorer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(scorer)
        writer = scorer.write_json_atomic
        result = scorer.evaluate('/submission', 'final', '/tests/model',
                                 '/tests/private/final.jsonl')
    except (Exception, KeyboardInterrupt) as exc:
        result = {
            'validity': None,
            'failure_category': 'cancelled' if isinstance(exc, KeyboardInterrupt) else 'infrastructure',
            'native_metric': None,
            'reward': None,
            'rows': 0,
            'elapsed_seconds': time.perf_counter() - started,
            'artifact_hash': None,
            'execution_scope': {
                'suite': 'final',
                'boundary': 'numeric artifact only; candidate code never executed',
                'requirements': ['REQ-06', 'REQ-07', 'REQ-08']
            }
        }
    writer(log_dir / 'result.json', result)
    if result['validity'] is True and result['reward'] is not None:
        # Full caller result schema, including the native, unmodified reward.
        writer(reward_path, {"reward": result["reward"]})
    print(json.dumps(result, allow_nan=False, sort_keys=True))
    return 0 if result['validity'] is True else 2


if __name__ == '__main__':
    raise SystemExit(main())
