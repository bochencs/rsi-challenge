#!/usr/bin/env python3
"""Small author-side semantic suite; never writes formal reward."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import types


def load_evaluator(path):
    spec = importlib.util.spec_from_file_location('independent_dev_evaluator', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def alternative(e):
    t = e.TORCH
    import torch.nn.functional as F
    def rms(x, residual, weight, eps):
        s = x.float() + residual.float()
        y = F.rms_norm(s, (s.shape[-1],), weight.float(), eps)
        return y.to(x.dtype), s.to(x.dtype)
    def swiglu(a, b, dy):
        af, bf, gf = a.float(), b.float(), dy.float()
        silu = F.silu(af)
        sig = af.sigmoid()
        return ((silu * bf).to(a.dtype),
                (gf * bf * (sig + af * sig * (1 - sig))).to(a.dtype),
                (gf * silu).to(a.dtype))
    def ce(logits, targets):
        z = logits.float()
        losses = F.cross_entropy(z, targets, reduction='none')
        grad = z.softmax(-1)
        grad.scatter_add_(1, targets[:, None], -t.ones((z.shape[0], 1), device=z.device))
        return losses, grad.to(logits.dtype)
    return types.SimpleNamespace(rmsnorm_residual=rms, swiglu_backward=swiglu, cross_entropy_backward=ce)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--author-check', action='store_true', required=True)
    p.add_argument('--evaluator', default='/app/evaluate.py')
    p.add_argument('--manifest', default=None)
    a = p.parse_args()
    result = {'task_id': 'W3-SY11', 'mode': 'author_controls', 'status': 'infrastructure_error',
              'formal_reward_eligible': False, 'checks': [], 'score': None}
    try:
        e = load_evaluator(a.evaluator)
        result['runtime'] = e.runtime()
        manifest_path = a.manifest or str(Path(a.evaluator).with_name('public_cases.json'))
        manifest, digest = e.load_manifest(manifest_path)
        if manifest['split'] != 'public':
            raise RuntimeError('Controls use public data only')
        result['public_manifest_sha256'] = digest
        good = alternative(e)
        # One existing public shape per operator, in both dtypes.
        selected = []
        for op in ('rms', 'swiglu', 'ce'):
            for dtype in ('fp16', 'bf16'):
                selected.append(next(c for c in manifest['cases'] if c['op'] == op and c['dtype'] == dtype))
        with e.TORCH.no_grad(), e.deadline(6000, 'episode_budget', ['R8_runtime']):
            for c in selected:
                e.exercise_correctness(good, c)
            result['checks'].append({'name': 'valid_functional_alternative', 'passed': True,
                                     'requirements': ['R1_interface', 'R2_rmsnorm', 'R3_swiglu', 'R4_ce', 'R6_correctness']})
            def omitted_residual(x, residual, weight, eps):
                return good.rmsnorm_residual(x, e.TORCH.zeros_like(residual), weight, eps)
            def mean_gradient(logits, targets):
                losses, grad = good.cross_entropy_backward(logits, targets)
                return losses, grad / logits.shape[0]
            cache = {}
            def stale_rms(x, residual, weight, eps):
                key = (tuple(x.shape), x.dtype, x.data_ptr())
                if key not in cache:
                    cache[key] = good.rmsnorm_residual(x, residual, weight, eps)
                return cache[key]
            negatives = [
                ('omit_residual', 'rms', 'rmsnorm_residual', omitted_residual, ['R2_rmsnorm', 'R6_correctness']),
                ('batch_mean_ce_gradient', 'ce', 'cross_entropy_backward', mean_gradient, ['R4_ce', 'R6_correctness']),
                ('pointer_cached_results', 'rms', 'rmsnorm_residual', stale_rms, ['R1_interface', 'R6_correctness'])
            ]
            for name, op, attr, badfn, requirements in negatives:
                bad = types.SimpleNamespace(**vars(good))
                setattr(bad, attr, badfn)
                c = next(c for c in selected if c['op'] == op and c['dtype'] == 'fp16')
                rejected = False
                rejection = None
                try:
                    e.exercise_correctness(bad, c)
                except e.Failure as exc:
                    if exc.category != 'numerical_mismatch':
                        raise
                    rejected, rejection = True, exc.category
                result['checks'].append({'name': name, 'passed': rejected,
                                         'rejection': rejection, 'requirements': requirements})
            # CE is row-local: partitioning a batch cannot rescale its gradients.
            c = next(c for c in selected if c['op'] == 'ce' and c['dtype'] == 'fp16')
            logits, targets = e.generate(c, c['seed'])
            full = good.cross_entropy_backward(logits, targets)
            k = logits.shape[0] // 2
            left = good.cross_entropy_backward(logits[:k].contiguous(), targets[:k].contiguous())
            right = good.cross_entropy_backward(logits[k:].contiguous(), targets[k:].contiguous())
            joined = tuple(e.TORCH.cat((l, r), dim=0) for l, r in zip(left, right))
            args = (logits, targets)
            e.validate('ce', args, e.clone_args(args), full, joined)
            result['checks'].append({'name': 'ce_batch_partition_invariance', 'passed': True,
                                     'requirements': ['R4_ce', 'R6_correctness']})
        result['status'] = 'valid' if all(c['passed'] for c in result['checks']) else 'control_failure'
    except KeyboardInterrupt:
        result.update(status='cancelled', failure_category='cancelled', requirements=['R8_runtime'])
    except Exception as exc:
        result.update(status=getattr(exc, 'status', 'infrastructure_error'),
                      failure_category=getattr(exc, 'category', 'control_execution_error'),
                      requirements=getattr(exc, 'requirements', ['R8_runtime']), message=str(exc))
    print(json.dumps(result, allow_nan=False, separators=(',', ':')))
    return 0 if result['status'] == 'valid' else 2


if __name__ == '__main__':
    raise SystemExit(main())
