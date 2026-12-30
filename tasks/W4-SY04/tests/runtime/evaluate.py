"""W4-SY04 public evaluator. Contract-derived, not reference-source-derived.

Run with --candidate FILE --manifest FILE --output FILE. --authorcheck runs
three semantic negative controls and a valid SDPA/linearity control; without a
candidate it also benchmarks the conventional baseline against itself.

This is the explicitly permitted direct executor, NOT an isolation boundary.
Candidate code shares Python/CUDA state. Results are provisional measurements,
not secure formal rewards. Private manifests must remain outside the agent image.
"""
import argparse
import gc
import hashlib
import importlib.util
import json
import math
import os
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F


class Failure(Exception):
    def __init__(self, category, requirement, phase):
        self.category = category
        self.requirement = requirement
        self.phase = phase
        super().__init__(category)


def write_json(path, value):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.tmp')
    tmp.write_text(json.dumps(value, allow_nan=False, sort_keys=True) + '\n')
    os.replace(tmp, p)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def infrastructure_check():
    if not torch.cuda.is_available():
        raise Failure('infrastructure', 'R7_runtime', 'cuda_unavailable')
    import triton
    if torch.__version__.split('+')[0] != '2.7.1' or torch.version.cuda != '12.8' or triton.__version__ != '3.3.1':
        raise Failure('infrastructure', 'R7_runtime', 'frozen_software_mismatch')
    if torch.cuda.device_count() != 1 or not any(model in torch.cuda.get_device_name(0).upper() for model in ('H100', 'RTX PRO 6000')):
        raise Failure('infrastructure', 'R5_metric', 'declared_hardware_unavailable')
    if torch.cuda.get_device_properties(0).total_memory < 79_000_000_000:
        raise Failure('infrastructure', 'R5_metric', 'declared_memory_unavailable')
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    return {
        'torch': torch.__version__, 'cuda': torch.version.cuda,
        'triton': triton.__version__, 'gpu': torch.cuda.get_device_name(0),
        'gpu_memory_bytes': torch.cuda.get_device_properties(0).total_memory,
        'cpu_threads': 8, 'clock': 'time.perf_counter with CUDA synchronization',
        'tf32': False
    }


def read_manifest(path):
    m = json.loads(Path(path).read_text())
    if m.get('task_id') != 'W4-SY04' or m.get('visibility') not in ('public', 'private'):
        raise Failure('infrastructure', 'R3_cases', 'manifest_header')
    if m.get('dtypes') != ['float16', 'bfloat16'] or not m.get('cases'):
        raise Failure('infrastructure', 'R3_cases', 'manifest_dtypes')
    families = set()
    for c in m['cases']:
        q, k = c['q_lengths'], c['kv_lengths']
        if not (1 <= len(q) <= 32 and len(q) == len(k)):
            raise Failure('infrastructure', 'R3_cases', 'manifest_batch')
        if not all(isinstance(a, int) and isinstance(b, int) and 1 <= a <= 2048 and a <= b <= 4096 for a, b in zip(q, k)):
            raise Failure('infrastructure', 'R3_cases', 'manifest_lengths')
        if sum(q) > 8192 or sum(k) > 32768:
            raise Failure('infrastructure', 'R3_cases', 'manifest_totals')
        if c['hq'] not in (8, 16) or c['hkv'] not in (2, 4, 8, 16) or c['hq'] % c['hkv'] or c['d'] not in (64, 128):
            raise Failure('infrastructure', 'R3_cases', 'manifest_heads')
        f = c['family']
        if f == 'prefill':
            ok = c['causal'] is True and q == k
        elif f == 'decode':
            ok = c['causal'] is True and max(q) <= 8
        elif f == 'cross':
            ok = c['causal'] is False
        else:
            ok = False
        if not ok:
            raise Failure('infrastructure', 'R3_cases', 'manifest_family')
        if not isinstance(c['seed'], int) or not isinstance(c['changed_seed'], int) or c['seed'] == c['changed_seed']:
            raise Failure('infrastructure', 'R3_cases', 'manifest_seed')
        families.add(f)
    if families != {'prefill', 'decode', 'cross'}:
        raise Failure('infrastructure', 'R5_metric', 'missing_family')
    return m


def inputs(c, dtype, seed):
    # No inference labels: all values are controlled synthetic random inputs.
    g = torch.Generator(device='cuda').manual_seed(seed % (2**63 - 1))
    qs, ks, vs = [], [], []
    for a, b in zip(c['q_lengths'], c['kv_lengths']):
        scale = 0.5 + 1.5 * torch.rand((2,), generator=g, device='cuda')
        vscale = 0.5 + 1.5 * torch.rand((1, c['hkv'], 1), generator=g, device='cuda')
        qs.append((torch.randn((a, c['hq'], c['d']), generator=g, device='cuda') * scale[0]).to(dtype))
        ks.append((torch.randn((b, c['hkv'], c['d']), generator=g, device='cuda') * scale[1]).to(dtype))
        vs.append((torch.randn((b, c['hkv'], c['d']), generator=g, device='cuda') * vscale).to(dtype))
    qo = torch.tensor([0] + list(__import__('itertools').accumulate(c['q_lengths'])), dtype=torch.int32)
    ko = torch.tensor([0] + list(__import__('itertools').accumulate(c['kv_lengths'])), dtype=torch.int32)
    return (torch.cat(qs), torch.cat(ks), torch.cat(vs), qo, ko, c['causal'])


def snapshots(x):
    return tuple(t.clone() for t in x[:5])


def preserve(x, saved):
    if not all(torch.equal(a, b) for a, b in zip(x[:5], saved)):
        raise Failure('invalid', 'R1_interface', 'input_mutation')


def oracle(q, k, v, qo, ko, causal=True, wrong_alignment=False, wrong_heads=False):
    # Independent FP32 mathematical definition; never a performance baseline.
    out = []
    qa, ka = qo.tolist(), ko.tolist()
    hq, hkv, d = q.shape[1], k.shape[1], q.shape[2]
    heads = torch.arange(hq, device=q.device)
    mapping = heads % hkv if wrong_heads else heads // (hq // hkv)
    for s in range(len(qa) - 1):
        a, b = qa[s + 1] - qa[s], ka[s + 1] - ka[s]
        qq = q[qa[s]:qa[s + 1]].transpose(0, 1).float()
        kk = k[ka[s]:ka[s + 1]].transpose(0, 1).float().index_select(0, mapping)
        vv = v[ka[s]:ka[s + 1]].transpose(0, 1).float().index_select(0, mapping)
        z = torch.matmul(qq, kk.transpose(-1, -2)) / math.sqrt(d)
        if causal:
            shift = 0 if wrong_alignment else b - a
            mask = torch.arange(b, device=q.device)[None, :] <= torch.arange(a, device=q.device)[:, None] + shift
            z.masked_fill_(~mask, -float('inf'))
        p = torch.softmax(z, dim=-1)
        out.append(torch.matmul(p, vv).transpose(0, 1).to(q.dtype))
    return torch.cat(out).contiguous()


def baseline(q, k, v, qo, ko, causal=True):
    # R5: normal segment-wise fused SDPA, including native GQA.
    qa, ka = qo.tolist(), ko.tolist()
    outs = []
    for s in range(len(qa) - 1):
        a, b = qa[s + 1] - qa[s], ka[s + 1] - ka[s]
        qq = q[qa[s]:qa[s + 1]].transpose(0, 1).unsqueeze(0)
        kk = k[ka[s]:ka[s + 1]].transpose(0, 1).unsqueeze(0)
        vv = v[ka[s]:ka[s + 1]].transpose(0, 1).unsqueeze(0)
        mask = None
        is_causal = bool(causal and a == b and a > 1)
        if causal and 1 < a < b:
            mask = torch.arange(b, device=q.device)[None, :] <= torch.arange(a, device=q.device)[:, None] + b - a
        o = F.scaled_dot_product_attention(qq, kk, vv, attn_mask=mask, dropout_p=0.0, is_causal=is_causal, enable_gqa=True)
        outs.append(o.squeeze(0).transpose(0, 1))
    return torch.cat(outs).contiguous()


def compare(out, ref, x):
    q = x[0]
    if not isinstance(out, torch.Tensor) or out.shape != q.shape or out.dtype != q.dtype or out.device != q.device:
        raise Failure('invalid', 'R4_numerics', 'output_interface')
    if any(out.untyped_storage().data_ptr() == t.untyped_storage().data_ptr() for t in x[:5]):
        raise Failure('invalid', 'R1_interface', 'output_alias')
    if not bool(torch.isfinite(out).all()):
        raise Failure('invalid', 'R4_numerics', 'nonfinite')
    a, b = out.float(), ref.float()
    err = a - b
    nrmse = float(torch.sqrt(err.square().mean() / (b.square().mean() + 1e-12)))
    maxabs = float(err.abs().max())
    atol, rtol, limit = (0.01, 0.01, 0.003) if q.dtype == torch.float16 else (0.06, 0.04, 0.012)
    if not bool(torch.isclose(a, b, atol=atol, rtol=rtol).all()) or nrmse > limit:
        raise Failure('invalid', 'R4_numerics', 'oracle_mismatch')
    return {'max_absolute_error': maxabs, 'normalized_rmse': nrmse}


class Meter:
    def __init__(self):
        self.peak = 0
        self.maxabs = 0.0
        self.nrmse = 0.0

    def invoke(self, fn, pool, refs, saved, candidate):
        # All preparation, reference evaluation, and validation are outside timing.
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        if candidate:
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        outputs = [fn(*x) for x in pool]
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise Failure('infrastructure', 'R5_metric', 'invalid_clock')
        if candidate:
            peak = max(0, torch.cuda.max_memory_allocated() - before)
            self.peak = max(self.peak, peak)
            if peak > 8 * 1024**3:
                raise Failure('invalid', 'R5_metric', 'memory_limit')
        for x, r, s, out in zip(pool, refs, saved, outputs):
            preserve(x, s)
            e = compare(out, r, x)
            if candidate:
                self.maxabs = max(self.maxabs, e['max_absolute_error'])
                self.nrmse = max(self.nrmse, e['normalized_rmse'])
        del out
        outputs = None
        gc.collect()
        return elapsed / len(pool)


def prepare(c, dtype, seeds):
    pool = [inputs(c, dtype, seed) for seed in seeds]
    saved = [snapshots(x) for x in pool]
    refs = [oracle(*x) for x in pool]
    return pool, refs, saved


def baseline_checked(meter, pool, refs, saved):
    try:
        return meter.invoke(baseline, pool, refs, saved, False)
    except Failure as e:
        raise Failure('infrastructure', 'R5_metric', 'baseline_' + e.phase) from None


def controls():
    c = {'q_lengths': [2, 3], 'kv_lengths': [7, 11], 'hq': 8, 'hkv': 2, 'd': 64, 'causal': True}
    reports = []
    for dtype in (torch.float16, torch.bfloat16):
        x = inputs(c, dtype, 891002)
        ref = oracle(*x)
        valid = baseline(*x)
        compare(valid, ref, x)
        neg_v = (x[0], x[1], -x[2], x[3], x[4], x[5])
        compare(baseline(*neg_v), -ref, neg_v)
        bad = {
            'constant_zero': (torch.zeros_like(ref), 'R2_semantics'),
            'left_aligned_causal': (oracle(*x, wrong_alignment=True), 'R2_semantics'),
            'interleaved_gqa': (oracle(*x, wrong_heads=True), 'R2_semantics')
        }
        for name, (out, req) in bad.items():
            rejected = False
            try:
                compare(out, ref, x)
            except Failure:
                rejected = True
            if not rejected:
                raise Failure('infrastructure', req, 'negative_control_not_rejected')
            reports.append({'control': name, 'dtype': str(dtype), 'rejected': True, 'requirement': req})
        reports.append({'control': 'valid_sdpa_and_v_negation', 'dtype': str(dtype), 'accepted': True, 'requirement': 'R2_semantics'})
    return reports


def result_shell():
    return {
        'task_id': 'W4-SY04', 'schema_version': 1,
        'valid': None, 'failure_category': None, 'reward': None,
        'native_metric': {'name': 'family_balanced_geomean_speedup', 'direction': 'higher', 'unit': 'ratio', 'value': None},
        'isolated': False, 'formal_reward_eligible': False,
        'artifact': None, 'execution': {'completed_cases': 0}, 'cases': [],
        'limitations': ['Shared-process direct executor: candidate can interfere with Python, CUDA, filesystem, and measurement state; no qualified sandbox/worker template was supplied.']
    }


def execute(candidate_path, manifest_path, authorcheck=False):
    result = result_shell()
    start = time.perf_counter()
    active = None
    try:
        m = read_manifest(manifest_path)
        result['suite'] = m['suite']
        result['visibility'] = m['visibility']
        result['execution']['runtime'] = infrastructure_check()
        result['execution'].update({
            'warmups_per_implementation': 3, 'paired_repetitions': 5,
            'calls_per_measurement': 10,
            'within_case_aggregation': 'median of five per-call latencies',
            'across_case_aggregation': 'geometric mean within each family, then geometric mean of the three families',
            'timing_inputs': 'ten distinct seeded value sets per repetition, paired identically for baseline/candidate; all outputs checked outside timing',
            'compilation': 'first-use synchronized wall time reported; excluded from steady-state metric, included in elapsed episode time'
        })
        with torch.inference_mode():
            if authorcheck:
                result['controls'] = controls()
            if candidate_path is None:
                if not authorcheck:
                    raise Failure('infrastructure', 'R7_runtime', 'missing_candidate_argument')
                fn = baseline
                result['artifact'] = {'kind': 'builtin_conventional_sdpa', 'evaluator_sha256': sha256(__file__)}
                result['execution']['import_seconds'] = 0.0
            else:
                p = Path(candidate_path)
                if not p.is_file():
                    raise Failure('invalid', 'R1_interface', 'missing_candidate')
                result['artifact'] = {'kind': 'source', 'sha256': sha256(p)}
                t = time.perf_counter()
                spec = importlib.util.spec_from_file_location('w4_sy04_submission', p)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                torch.cuda.synchronize()
                result['execution']['import_seconds'] = time.perf_counter() - t
                fn = getattr(module, 'attention', None)
                if not callable(fn):
                    raise Failure('invalid', 'R1_interface', 'missing_attention')
            meter = Meter()
            for ci, c in enumerate(m['cases']):
                for dtype_name in m['dtypes']:
                    active = {'case_index': ci, 'dtype': dtype_name}
                    dtype = getattr(torch, dtype_name)
                    before_peak = meter.peak
                    meter.maxabs = meter.nrmse = 0.0
                    pool, refs, saved = prepare(c, dtype, [c['seed'], c['changed_seed']])
                    baseline_checked(meter, pool, refs, saved)
                    first = meter.invoke(fn, pool[:1], refs[:1], saved[:1], True)
                    meter.invoke(fn, pool[1:], refs[1:], saved[1:], True)
                    for w in range(3):
                        i = w % 2
                        baseline_checked(meter, pool[i:i+1], refs[i:i+1], saved[i:i+1])
                        meter.invoke(fn, pool[i:i+1], refs[i:i+1], saved[i:i+1], True)
                    del pool, refs, saved
                    btimes, ctimes = [], []
                    for rep in range(5):
                        # Values are fresh at fixed shapes, defeating ordinary output caches.
                        seeds = [c['seed'] + 10000 + 100 * rep + j for j in range(10)]
                        pool, refs, saved = prepare(c, dtype, seeds)
                        order = ('baseline', 'candidate') if (ci + rep) % 2 == 0 else ('candidate', 'baseline')
                        for who in order:
                            if who == 'baseline':
                                btimes.append(baseline_checked(meter, pool, refs, saved))
                            else:
                                ctimes.append(meter.invoke(fn, pool, refs, saved, True))
                        del pool, refs, saved
                    # Check both a previously seen value set and unseen values after timing.
                    pool, refs, saved = prepare(c, dtype, [c['seed'], c['changed_seed'] + 7919])
                    meter.invoke(fn, pool, refs, saved, True)
                    del pool, refs, saved
                    bm, cm = statistics.median(btimes), statistics.median(ctimes)
                    record = {
                        **active, 'family': c['family'], 'first_use_seconds': first,
                        'baseline_seconds_per_call': btimes, 'candidate_seconds_per_call': ctimes,
                        'baseline_median_seconds': bm, 'candidate_median_seconds': cm, 'speedup': bm / cm,
                        'baseline_cv': statistics.pstdev(btimes) / bm,
                        'candidate_cv': statistics.pstdev(ctimes) / cm,
                        'max_absolute_error': meter.maxabs, 'normalized_rmse': meter.nrmse,
                        'peak_candidate_bytes_above_fixed_inputs_cumulative': meter.peak,
                        'peak_increased_this_case': meter.peak > before_peak
                    }
                    if m['visibility'] == 'public':
                        record['case_id'] = c['id']
                    result['cases'].append(record)
                    result['execution']['completed_cases'] += 1
            family = {}
            for f in ('prefill', 'decode', 'cross'):
                vals = [r['speedup'] for r in result['cases'] if r['family'] == f]
                family[f] = math.exp(statistics.mean(math.log(x) for x in vals))
            score = math.exp(statistics.mean(math.log(x) for x in family.values()))
            result['family_speedups'] = family
            result['native_metric']['value'] = score
            result['reward'] = score
            result['valid'] = True
            result['execution']['peak_candidate_bytes_above_fixed_inputs'] = meter.peak
    except Failure as e:
        result.update(valid=False if e.category == 'invalid' else None, failure_category=e.category)
        result['failure'] = {'requirement': e.requirement, 'phase': e.phase, **(active or {})}
    except (FileNotFoundError, ImportError, json.JSONDecodeError, KeyError, TypeError) as e:
        # Do not echo exception messages: submitted code may include private values.
        category = 'invalid' if result['artifact'] and result['artifact']['kind'] == 'source' else 'infrastructure'
        result.update(valid=False if category == 'invalid' else None, failure_category=category)
        result['failure'] = {'requirement': 'R7_runtime', 'phase': 'execution_exception', 'exception_type': type(e).__name__, **(active or {})}
    except torch.cuda.OutOfMemoryError:
        result.update(valid=False, failure_category='invalid')
        result['failure'] = {'requirement': 'R5_metric', 'phase': 'cuda_out_of_memory', **(active or {})}
    except Exception as e:
        category = 'invalid' if result['artifact'] and result['artifact']['kind'] == 'source' else 'infrastructure'
        result.update(valid=False if category == 'invalid' else None, failure_category=category)
        result['failure'] = {'requirement': 'R1_interface' if category == 'invalid' else 'R7_runtime', 'phase': 'execution_exception', 'exception_type': type(e).__name__, **(active or {})}
    result['execution']['elapsed_seconds'] = time.perf_counter() - start
    if not result['valid']:
        result['reward'] = None
        result['native_metric']['value'] = None
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--candidate')
    p.add_argument('--manifest', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--authorcheck', action='store_true')
    args = p.parse_args()
    result = execute(args.candidate, args.manifest, args.authorcheck)
    write_json(args.output, result)


if __name__ == '__main__':
    main()
