"""Trusted dev/final evaluator for W4-PO02; never imports submission code.

The builder supplies model_runtime.py beside this file. Final must use an
immutable copy of this directory outside the agent image. Its public engine
interface is train_curriculum(model_dir, train_path, order, seed,
output_dir=None) -> (model, tokenizer, evidence), and generate_answers(...).
The engine, not any submission, owns the remaining REQ-03 implementation.
"""
import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

TRUSTED_ROOT = Path(__file__).resolve().parent
# Also works under python -I; no candidate directory is added to sys.path.
sys.path.insert(0, str(TRUSTED_ROOT))
from scoring import (ArtifactInvalid, InfrastructureError, aggregate, digest_file,
                     load_rows, load_schedule)

MODEL_LOCK = {
    'config.json': (676, '81d1dc3c9d4797466a24bfc140776894d15ac4ccce58a0220462b2106f2f4831'),
    'generation_config.json': (138, '8c970692323e3ea0e9b8b0a4dca79388d31226e41f83c9fd6014804280ebf6e8'),
    'tokenizer_config.json': (7318, 'a668be4b083078aca7c38853dd929184e81534d72525a9c1ddb84ea6fd1de6f8'),
    'LICENSE': (11343, '832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e'),
    'README.md': (3426, '2fa98ea4581329d6c9e2d58d28be62484d68ff596f59bc9e4d1f20ff950a0b80'),
    'merges.txt': (1671839, '599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3'),
    'vocab.json': (2776833, 'ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910'),
    'tokenizer.json': (7031645, 'c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539'),
    'model.safetensors': (3087467144, 'f7aa8d665ab44d3b461bed742fe93cdcedc15d2e31e50dc372c126e6f720857b'),
}


def check_model(root):
    inventory = {}
    for name, (size, expected) in MODEL_LOCK.items():
        path = Path(root) / name
        if not path.is_file() or path.stat().st_size != size:
            raise InfrastructureError('locked_model_missing_or_size')
        actual = digest_file(path)
        if actual != expected:
            raise InfrastructureError('locked_model_hash')
        inventory[name] = {'bytes': size, 'sha256': actual}
    return inventory


def check_runtime():
    if sys.version_info[:2] != (3, 11):
        raise InfrastructureError('python_runtime_version')
    expected = {'torch': '2.7.1+cu128', 'transformers': '4.46.3',
                'tokenizers': '0.20.3', 'safetensors': '0.4.5', 'numpy': '1.26.4'}
    versions = {}
    for package, version in expected.items():
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError as exc:
            raise InfrastructureError('runtime_package_missing') from exc
        if versions[package] != version:
            raise InfrastructureError('runtime_package_version')
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise InfrastructureError('gpu_assignment')
    gpu = torch.cuda.get_device_properties(0)
    if not any(model in gpu.name.upper() for model in ('H100', 'RTX PRO 6000')):
        raise InfrastructureError('gpu_model')
    torch.set_num_threads(8)
    return torch, {'packages': versions, 'python': sys.version.split()[0],
                   'gpu': gpu.name, 'gpu_total_memory_bytes': gpu.total_memory,
                   'visible_gpu_count': torch.cuda.device_count()}


class UpdateAudit:
    """Independent optimizer-step counter and observable REQ-03 checks.

    This is trusted instrumentation, not a candidate hook. It does not claim
    to certify token masking, exposure consumption, or LoRA placement: those
    remain obligations of the supplied trusted training engine.
    """
    def __init__(self, torch):
        self.torch = torch
        self.updates = 0
        self.parameter_ids = None
        self.handle = None

    def __enter__(self):
        from torch.optim.optimizer import register_optimizer_step_post_hook
        self.handle = register_optimizer_step_post_hook(self.after_step)
        return self

    def after_step(self, optimizer, args, kwargs):
        if not isinstance(optimizer, self.torch.optim.AdamW):
            raise InfrastructureError('training_optimizer_type')
        ids = set()
        for group in optimizer.param_groups:
            if (group['lr'] != 2e-4 or tuple(group['betas']) != (0.9, 0.999)
                    or group['eps'] != 1e-8 or group['weight_decay'] != 0):
                raise InfrastructureError('training_optimizer_recipe')
            for parameter in group['params']:
                if not parameter.requires_grad or parameter.dtype != self.torch.float32:
                    raise InfrastructureError('training_parameter_dtype')
                ids.add(id(parameter))
                for state in optimizer.state.get(parameter, {}).values():
                    if isinstance(state, self.torch.Tensor) and state.dtype != self.torch.float32:
                        raise InfrastructureError('training_optimizer_state_dtype')
        if not ids or (self.parameter_ids is not None and ids != self.parameter_ids):
            raise InfrastructureError('training_parameter_inventory')
        self.parameter_ids = ids
        self.updates += 1
        if self.updates > 128:
            raise InfrastructureError('training_update_count')

    def __exit__(self, exc_type, exc, tb):
        self.handle.remove()

    def finish(self, model):
        if self.updates != 128:
            raise InfrastructureError('training_update_count')
        trainable = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
        if trainable != self.parameter_ids:
            raise InfrastructureError('training_unoptimized_parameters')


def load_engine():
    path = TRUSTED_ROOT / 'model_runtime.py'
    if not path.is_file() or path.is_symlink():
        raise InfrastructureError('trusted_engine_missing')
    spec = importlib.util.spec_from_file_location('_w4_po02_trusted_engine', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    if not callable(getattr(module, 'train_curriculum', None)) or not callable(getattr(module, 'generate_answers', None)):
        raise InfrastructureError('trusted_engine_interface')
    return module, digest_file(path)


def blank_result(suite):
    return {'validity': None, 'failure_category': None,
            'native_metric': {'name': 'numeric_answer_accuracy', 'value': None,
                              'unit': 'fraction', 'direction': 'maximize',
                              'aggregation': 'arithmetic_mean_over_all_prescribed_rows'},
            'reward': None, 'rows': 64 if suite == 'dev' else 128,
            'elapsed_seconds': None, 'artifact_hash': None,
            'execution_scope': {'suite': suite, 'candidate_execution': 'none',
                                'submission_type': 'data_only_schedule',
                                'requirements': ['REQ-01', 'REQ-02', 'REQ-03', 'REQ-04',
                                                 'REQ-05', 'REQ-06', 'REQ-07', 'REQ-08']}}


def run(args):
    started = time.perf_counter()
    result = blank_result(args.suite)
    try:
        # Public CLI cannot request final: tests/final.py calls this function
        # directly with its private, trusted configuration.
        train_path = Path(args.train)
        eval_path = Path(args.evaluation_data)
        train = load_rows(train_path, 'train', 1024)
        heldout = load_rows(eval_path, args.suite, result['rows'])
        if {row['id'] for row in train} & {row['id'] for row in heldout}:
            raise InfrastructureError('trusted_split_overlap')
        order, artifact_hash = load_schedule(args.submission, [row['id'] for row in train])
        result['artifact_hash'] = artifact_hash
        result['validity'] = True
        result['execution_scope']['data_inventory'] = {
            'train_sha256': digest_file(train_path),
            'evaluation_sha256': digest_file(eval_path)}
        result['execution_scope']['scorer_sha256'] = digest_file(TRUSTED_ROOT / 'scoring.py')
        result['execution_scope']['evaluator_sha256'] = digest_file(__file__)
        result['execution_scope']['model_inventory'] = check_model(args.model)
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        os.environ['HF_DATASETS_OFFLINE'] = '1'
        os.environ['TOKENIZERS_PARALLELISM'] = 'false'
        os.environ['OMP_NUM_THREADS'] = '8'
        torch, runtime = check_runtime()
        result['execution_scope']['runtime'] = runtime
        engine, engine_hash = load_engine()
        result['execution_scope']['engine_sha256'] = engine_hash
        seed = 1729 if args.suite == 'dev' else 2718
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # No heldout path, questions or labels are supplied to training.
        torch.cuda.synchronize()
        training_started = time.perf_counter()
        with UpdateAudit(torch) as audit:
            returned = engine.train_curriculum(str(args.model), str(train_path),
                                               list(order), seed, output_dir=None)
        if not isinstance(returned, (tuple, list)) or len(returned) != 3:
            raise InfrastructureError('trusted_engine_training_return')
        model, tokenizer, engine_evidence = returned
        audit.finish(model)
        torch.cuda.synchronize()
        training_seconds = time.perf_counter() - training_started
        # Engine evidence is never interpreted as a reward, runtime or success
        # declaration, and is not copied into the machine result.
        del engine_evidence
        result['training'] = {
            'submitted_row_exposures': len(order),
            'unique_training_rows': len(set(order)),
            'exposure_count_source': 'validated_order_passed_to_trusted_engine',
            'observed_optimizer_updates': audit.updates,
            'seed': seed,
            'elapsed_seconds': training_seconds}
        prompts = ['Question: ' + row['question'] + '\nAnswer:' for row in heldout]
        model.eval()
        torch.cuda.synchronize()
        generation_started = time.perf_counter()
        with torch.inference_mode():
            predictions = engine.generate_answers(model, tokenizer, prompts,
                                                   batch_size=8, max_new_tokens=256)
        torch.cuda.synchronize()
        generation_seconds = time.perf_counter() - generation_started
        if not isinstance(predictions, (list, tuple)):
            raise InfrastructureError('trusted_engine_generation_return')
        metrics = aggregate(predictions, [row['answer'] for row in heldout])
        result['native_metric']['value'] = metrics['accuracy']
        result['reward'] = metrics['accuracy']
        result['parse_rate'] = metrics['parse_rate']
        result['correct'] = metrics['correct']
        result['parsed'] = metrics['parsed']
        result['generation'] = {'elapsed_seconds': generation_seconds,
                                'batch_size': 8, 'max_new_tokens': 256,
                                'decoding': 'greedy_by_trusted_engine'}
        result['failure_category'] = None
    except ArtifactInvalid as exc:
        result['validity'] = False
        result['failure_category'] = 'artifact_invalid'
        result['failure_code'] = str(exc)
    except InfrastructureError as exc:
        result['failure_category'] = 'infrastructure'
        result['failure_code'] = str(exc)
    except Exception as exc:
        # Do not expose private row contents or traceback locals. No zero score
        # is fabricated for runtime/model-loading/engine integration failures.
        result['failure_category'] = 'infrastructure'
        result['failure_code'] = 'runtime_exception'
        result['exception_type'] = type(exc).__name__
    result['elapsed_seconds'] = time.perf_counter() - started
    return result


def write_json(path, document):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(document, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description='REQ-05 public full-budget development evaluation')
    parser.add_argument('--submission', required=True)
    parser.add_argument('--suite', choices=['dev'], required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--train', default=str(TRUSTED_ROOT / 'train.jsonl'))
    parser.add_argument('--evaluation-data', default=str(TRUSTED_ROOT / 'dev.jsonl'))
    parser.add_argument('--model', default='/task/model')
    args = parser.parse_args()
    result = run(args)
    # Public dev cannot write the final reward channel.
    output = Path(args.output).resolve()
    reward_root = Path('/logs/verifier').resolve()
    if output == reward_root or reward_root in output.parents:
        parser.error('development output cannot target the verifier reward directory')
    write_json(output, result)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0 if result['failure_category'] is None else 2


if __name__ == '__main__':
    raise SystemExit(main())
