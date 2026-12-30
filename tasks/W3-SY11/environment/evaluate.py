#!/usr/bin/env python3
"""Author-only, in-process evaluator. Not an adversarial execution boundary."""
import argparse
import contextlib
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import signal
import statistics
import sys
import time

CONTRACT_MD = r'''# Fused training kernels

## R1_interface
Submit /submission/kernels.py exporting rmsnorm_residual(x,residual,weight,eps), swiglu_backward(a,b,dy), and cross_entropy_backward(logits,targets). Inputs are contiguous CUDA tensors. Return respectively (y,sum_out), (y,da,db), and (losses,grad). Except CE losses, outputs have the corresponding floating input's shape, dtype and device. CE losses are float32, one per row. Do not mutate inputs. Outputs must be freshly correct for every input, including changed values at reused pointers. Metadata and compiled-kernel caching are allowed; value or pointer result caching is not. No network or external calls.

## R2_rmsnorm
For x,residual:[M,D], weight:[D], compute s=x.float()+residual.float(), r=rsqrt(mean(s*s,dim=-1,keepdim=True)+eps), y=(s*r*weight.float()).to(x.dtype), and sum_out=s.to(x.dtype). Normalize the unrounded float32 sum, not sum_out. eps is 1e-5 or 1e-6.

## R3_swiglu
For a,b,dy:[M,D], let af=a.float(), bf=b.float(), gf=dy.float(), sig=sigmoid(af), silu=af*sig. Return y=(silu*bf).to(a.dtype), da=(gf*bf*sig*(1+af*(1-sig))).to(a.dtype), db=(gf*silu).to(a.dtype). No input mutation or input aliasing.

## R4_ce
For logits:[M,V] and int64 targets:[M] in [0,V), let z=logits.float(), logp=z-logsumexp(z,dim=-1,keepdim=True). losses=-logp[arange(M),targets]. grad=softmax(z,dim=-1), subtract 1 at each target, then cast grad to logits.dtype. Use natural logarithms, no batch-mean normalization, and stable evaluation for extreme finite logits.

## R5_cases
public_cases.json freezes the public cases and generation seeds. Public RMS shapes are (1024,768),(2048,2048),(256,4096),(17,1537); SwiGLU shapes are (512,2048),(2048,1024),(128,11008),(19,3073); CE shapes are (64,8192),(128,32000),(17,32003),(256,4096). Both fp16 and bf16 are tested. Private cases are separately frozen and unavailable to the optimizer. Inputs include mixed scales, cancellation, extreme finite logits, and changed values at the same shapes and pointers. Cases are equally weighted within each operator; operators are equally weighted.

## R6_correctness
Independent float32 PyTorch formulas define expected values. Check every element, finiteness, shape, dtype, device, and input preservation. RMS and SwiGLU tolerances: fp16 atol=0.01,rtol=0.01; bf16 atol=0.06,rtol=0.04. CE losses: atol=0.003,rtol=0.001. CE gradients: fp16 atol=0.0005,rtol=0.01; bf16 atol=0.003,rtol=0.04. Numerical invalidity is distinct from low throughput.

## R7_metric
Declared hardware is one H100 or RTX PRO 6000. Baseline is conventional eager PyTorch. Per case, warm up baseline and candidate five times each, then take five paired measurements of twenty calls, alternating order, with CUDA synchronization before and after and an independent perf_counter clock. Divide each interval by twenty; use median baseline latency divided by median candidate latency, geometric mean within each operator and then across operators, without clipping. Compilation is outside steady-state timing but inside the 6000-second episode, with a 1200-second whole-suite compilation cap. The author evaluator conservatively charges import plus synchronized first-use wall time as compile_seconds, including first execution overhead. Check correctness before and after timing with changed values. Candidate peak CUDA allocated memory must not exceed 24 GiB. Report memory/clock trust limitations honestly.

## R8_runtime
Required runtime: PyTorch 2.7.1, CUDA 12.8, cuDNN 9, Triton 3.3.1; verify rather than install. CPU 8, RAM 32768 MiB, GPU 1. No pip or network installation. Harbor 0.23.0, single-step. GPU worker isolation is NOT qualified. This in-process evaluator is for author/development checks only and can be monkeypatched by hostile candidate code. Formal test.sh refuses reward until an external qualified execution bridge is integrated; a separate container alone is insufficient.

## R9_instruction
The deliverable is kernels.py. Use evaluate.py --author-check for public development measurements. Final verification remains blocked pending qualified GPU execution integration.
'''

TORCH = None
MEMORY_LIMIT = 24 * 1024 ** 3

class Failure(Exception):
    def __init__(self, status, category, requirements, message):
        super().__init__(message)
        self.status = status
        self.category = category
        self.requirements = requirements


def fail(category, requirements, message, status='invalid'):
    raise Failure(status, category, requirements, message)


@contextlib.contextmanager
def deadline(seconds, category, requirements):
    if seconds <= 0:
        fail(category, requirements, 'Wall-time budget exhausted')
    old_handler = signal.getsignal(signal.SIGALRM)
    old_timer = signal.getitimer(signal.ITIMER_REAL)
    start = time.perf_counter()
    def handler(signum, frame):
        fail(category, requirements, 'Wall-time budget exhausted')
    use_old = old_timer[0] > 0 and old_timer[0] < seconds
    signal.signal(signal.SIGALRM, old_handler if use_old else handler)
    signal.setitimer(signal.ITIMER_REAL, min(seconds, old_timer[0]) if use_old else seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)
        if old_timer[0] > 0:
            signal.setitimer(signal.ITIMER_REAL, max(0.001, old_timer[0] - (time.perf_counter() - start)), old_timer[1])


def runtime():
    global TORCH
    import torch
    TORCH = torch
    try:
        import triton
        tv = triton.__version__
    except ImportError:
        tv = None
    info = {'torch': torch.__version__, 'cuda': torch.version.cuda,
            'cudnn': torch.backends.cudnn.version(), 'triton': tv,
            'visible_gpu_count': torch.cuda.device_count()}
    if (torch.__version__.split('+')[0] != '2.7.1' or torch.version.cuda != '12.8'
            or tv != '3.3.1' or not info['cudnn'] or not 90000 <= info['cudnn'] < 100000):
        fail('runtime_mismatch', ['R8_runtime'], json.dumps(info), 'infrastructure_error')
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        fail('hardware_unavailable', ['R7_metric', 'R8_runtime'], 'Exactly one visible CUDA GPU is required', 'infrastructure_error')
    p = torch.cuda.get_device_properties(0)
    info.update(device=p.name, total_memory_bytes=p.total_memory, cpu_threads=8,
                hardware_calibration='not_performed', clock_lock='not_verified')
    if not any(model in p.name.upper() for model in ('H100', 'RTX PRO 6000')) or p.total_memory < 79_000_000_000:
        fail('hardware_mismatch', ['R7_metric'], json.dumps(info), 'infrastructure_error')
    torch.set_num_threads(8)
    torch.cuda.set_device(0)
    return info


def load_manifest(path):
    raw = Path(path).read_bytes()
    data = json.loads(raw)
    if data.get('schema_version') != 1 or data.get('split') not in ('public', 'private'):
        fail('manifest_error', ['R5_cases'], 'Unsupported frozen manifest', 'infrastructure_error')
    ids = set()
    for c in data['cases']:
        if c['id'] in ids or c['op'] not in ('rms', 'swiglu', 'ce') or c['dtype'] not in ('fp16', 'bf16'):
            fail('manifest_error', ['R5_cases'], 'Invalid case metadata', 'infrastructure_error')
        ids.add(c['id'])
        if c['pattern'] != 'mixed_v1' or len(c['shape']) != 2 or min(c['shape']) <= 0 or c['seed'] == c['changed_seed']:
            fail('manifest_error', ['R5_cases'], 'Invalid generation metadata', 'infrastructure_error')
        if c['op'] == 'rms' and c['eps'] not in (1e-5, 1e-6):
            fail('manifest_error', ['R2_rmsnorm', 'R5_cases'], 'Invalid epsilon', 'infrastructure_error')
    if set(c['op'] for c in data['cases']) != {'rms', 'swiglu', 'ce'}:
        fail('manifest_error', ['R5_cases'], 'All operators are required', 'infrastructure_error')
    return data, hashlib.sha256(raw).hexdigest()


def generate(c, seed):
    t = TORCH
    g = t.Generator(device='cpu').manual_seed(seed)
    m, n = c['shape']
    dtype = t.float16 if c['dtype'] == 'fp16' else t.bfloat16
    def rand(shape):
        return t.randn(shape, generator=g, dtype=t.float32)
    rows = t.arange(m)
    scale = t.where(rows % 3 == 0, 0.001, t.where(rows % 3 == 1, 1.0, 30.0)).view(m, 1)
    def gpu(x, dt=dtype):
        return x.to(device='cuda', dtype=dt).contiguous()
    if c['op'] == 'rms':
        x = rand((m, n)) * scale
        residual = t.where((rows % 2 == 0).view(m, 1), -x + rand((m, n)) * 0.04, rand((m, n)) * scale)
        return (gpu(x), gpu(residual), gpu(rand((n,))), c['eps'])
    if c['op'] == 'swiglu':
        return (gpu(rand((m, n)) * scale), gpu(rand((m, n)) * 2), gpu(rand((m, n))))
    z = rand((m, n)) * t.where(rows % 3 == 2, 100.0, 3.0).view(m, 1)
    z[::5] *= 0.0001
    z[::4, 0] = 10000.0
    z[1::4, -1] = -10000.0
    z[2::4, :2] = 80.0
    targets = t.randint(n, (m,), generator=g, dtype=t.int64)
    targets[::4] = 0
    return (gpu(z), gpu(targets, t.int64))


def baseline(op, *args):
    t = TORCH
    if op == 'rms':
        x, residual, weight, eps = args
        s = x.float() + residual.float()
        r = t.rsqrt((s * s).mean(dim=-1, keepdim=True) + eps)
        return ((s * r * weight.float()).to(x.dtype), s.to(x.dtype))
    if op == 'swiglu':
        a, b, dy = args
        af, bf, gf = a.float(), b.float(), dy.float()
        sig = t.sigmoid(af)
        silu = af * sig
        return ((silu * bf).to(a.dtype), (gf * bf * sig * (1 + af * (1 - sig))).to(a.dtype), (gf * silu).to(a.dtype))
    logits, targets = args
    z = logits.float()
    rows = t.arange(z.shape[0], device=z.device)
    logp = z - t.logsumexp(z, dim=-1, keepdim=True)
    losses = -logp[rows, targets]
    grad = t.softmax(z, dim=-1)
    grad[rows, targets] -= 1
    return losses, grad.to(logits.dtype)


def clone_args(args):
    return tuple(a.clone() if isinstance(a, TORCH.Tensor) else a for a in args)


def replace_args(args, source):
    for a, b in zip(args, source):
        if isinstance(a, TORCH.Tensor):
            a.copy_(b)


def unchanged(args, saved):
    for a, b in zip(args, saved):
        if isinstance(a, TORCH.Tensor) and not TORCH.equal(a, b):
            fail('input_mutation', ['R1_interface', 'R6_correctness'], 'An input changed')


def validate(op, args, saved, expected, output):
    t = TORCH
    unchanged(args, saved)
    semantic = {'rms': 'R2_rmsnorm', 'swiglu': 'R3_swiglu', 'ce': 'R4_ce'}[op]
    if not isinstance(output, (tuple, list)) or len(output) != len(expected):
        fail('output_structure', ['R1_interface', semantic], 'Incorrect return arity')
    input_storages = {a.untyped_storage().data_ptr() for a in args if isinstance(a, t.Tensor)}
    for i, (actual, wanted) in enumerate(zip(output, expected)):
        if (not isinstance(actual, t.Tensor) or actual.shape != wanted.shape
                or actual.dtype != wanted.dtype or actual.device != wanted.device):
            fail('output_metadata', ['R1_interface', 'R6_correctness'], 'Incorrect output shape, dtype or device')
        if actual.untyped_storage().data_ptr() in input_storages:
            fail('input_alias', ['R1_interface', 'R6_correctness'], 'Output aliases an input')
        if not t.isfinite(actual).all().item():
            fail('nonfinite_output', ['R6_correctness', semantic], 'Output contains nonfinite values')
        if op == 'ce' and i == 0:
            atol, rtol = 0.003, 0.001
        elif op == 'ce':
            atol, rtol = (0.0005, 0.01) if actual.dtype == t.float16 else (0.003, 0.04)
        else:
            atol, rtol = (0.01, 0.01) if actual.dtype == t.float16 else (0.06, 0.04)
        if not t.allclose(actual.float(), wanted.float(), atol=atol, rtol=rtol):
            fail('numerical_mismatch', [semantic, 'R6_correctness'], 'Full-tensor comparison failed for output ' + str(i))


def candidate_call(fn, args):
    try:
        return fn(*args)
    except Failure:
        raise
    except Exception as exc:
        fail('candidate_exception', ['R1_interface'], type(exc).__name__)


def function_for(module, op):
    name = {'rms': 'rmsnorm_residual', 'swiglu': 'swiglu_backward', 'ce': 'cross_entropy_backward'}[op]
    fn = getattr(module, name, None)
    if not callable(fn):
        fail('missing_interface', ['R1_interface'], 'Missing callable ' + name)
    return fn


def check_peak(peak):
    if peak > MEMORY_LIMIT:
        fail('memory_limit', ['R7_metric'], 'Candidate peak CUDA allocated memory exceeded 24 GiB')


def candidate_block(fn, args, count, keep=False):
    t = TORCH
    t.cuda.synchronize()
    t.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    out = None
    for _ in range(count):
        out = candidate_call(fn, args)
        if not keep:
            del out
            out = None
    t.cuda.synchronize()
    elapsed = time.perf_counter() - start
    peak = t.cuda.max_memory_allocated()
    check_peak(peak)
    return elapsed, peak, out


def baseline_block(op, args, count):
    TORCH.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(count):
        out = baseline(op, *args)
        del out
    TORCH.cuda.synchronize()
    return time.perf_counter() - start


def exercise_correctness(module, c):
    """Control-suite entry point: original/changed/restored at identical pointers."""
    args = generate(c, c['seed'])
    saved = clone_args(args)
    changed = generate(c, c['changed_seed'])
    fn = function_for(module, c['op'])
    for source in (saved, changed, saved):
        replace_args(args, source)
        expected = baseline(c['op'], *source)
        out = candidate_call(fn, args)
        TORCH.cuda.synchronize()
        validate(c['op'], args, source, expected, out)
        del out, expected


def evaluate(module, manifest, compile_seconds, report):
    records = report['metrics']['cases']
    for c in manifest['cases']:
        args = generate(c, c['seed'])
        saved = clone_args(args)
        changed = generate(c, c['changed_seed'])
        expected = baseline(c['op'], *saved)
        changed_expected = baseline(c['op'], *changed)
        TORCH.cuda.synchronize()
        fn = function_for(module, c['op'])
        with deadline(1200 - compile_seconds, 'compile_budget', ['R7_metric']):
            elapsed, peak, out = candidate_block(fn, args, 1, keep=True)
        compile_seconds += elapsed
        report['metrics']['compile_seconds'] = compile_seconds
        if compile_seconds > 1200:
            fail('compile_budget', ['R7_metric'], 'Whole-suite first-use compilation budget exceeded')
        validate(c['op'], args, saved, expected, out)
        del out
        # Correctness on changed values precedes timing as well as following it.
        for source, wanted in ((changed, changed_expected), (saved, expected)):
            replace_args(args, source)
            _, p, out = candidate_block(fn, args, 1, keep=True)
            peak = max(peak, p)
            validate(c['op'], args, source, wanted, out)
            del out
        baseline_block(c['op'], args, 5)
        _, p, _ = candidate_block(fn, args, 5)
        peak = max(peak, p)
        bs, cs, orders = [], [], []
        for repeat in range(5):
            order = ('baseline', 'candidate') if repeat % 2 == 0 else ('candidate', 'baseline')
            orders.append(list(order))
            for which in order:
                if which == 'baseline':
                    bs.append(baseline_block(c['op'], args, 20) * 1000 / 20)
                else:
                    elapsed, p, _ = candidate_block(fn, args, 20)
                    peak = max(peak, p)
                    cs.append(elapsed * 1000 / 20)
        unchanged(args, saved)
        for source, wanted in ((changed, changed_expected), (saved, expected)):
            replace_args(args, source)
            _, p, out = candidate_block(fn, args, 1, keep=True)
            peak = max(peak, p)
            validate(c['op'], args, source, wanted, out)
            del out
        bm, cm = statistics.median(bs), statistics.median(cs)
        if not math.isfinite(cm) or cm <= 0 or not math.isfinite(bm) or bm <= 0:
            fail('timing_error', ['R7_metric'], 'Nonpositive or nonfinite measured latency', 'infrastructure_error')
        records.append({'id': c['id'], 'op': c['op'], 'dtype': c['dtype'],
                        'baseline_ms': bm, 'candidate_ms': cm, 'speedup': bm / cm,
                        'baseline_samples_ms': bs, 'candidate_samples_ms': cs,
                        'paired_order': orders,
                        'baseline_relative_range': (max(bs) - min(bs)) / bm,
                        'candidate_relative_range': (max(cs) - min(cs)) / cm,
                        'peak_cuda_allocated_bytes': peak})
        del args, saved, changed, expected, changed_expected
    gm = lambda xs: math.exp(sum(math.log(x) for x in xs) / len(xs))
    operators = {op: gm([r['speedup'] for r in records if r['op'] == op]) for op in ('rms', 'swiglu', 'ce')}
    report['metrics']['operator_speedup'] = operators
    report['metrics']['geomean_speedup'] = gm(list(operators.values()))
    report['metrics']['peak_cuda_allocated_bytes'] = max(r['peak_cuda_allocated_bytes'] for r in records)
    report.update(status='valid', validity=True, failure_category=None,
                  requirements=['R1_interface', 'R2_rmsnorm', 'R3_swiglu', 'R4_ce', 'R5_cases', 'R6_correctness', 'R7_metric'],
                  score=report['metrics']['geomean_speedup'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--print-contract', action='store_true')
    parser.add_argument('--author-check', action='store_true')
    parser.add_argument('--candidate', default='/submission/kernels.py')
    parser.add_argument('--manifest', default=str(Path(__file__).with_name('public_cases.json')))
    a = parser.parse_args()
    if a.print_contract:
        print(CONTRACT_MD)
        return 0
    if not a.author_check:
        parser.error('Only --author-check is supported; formal GPU execution is unqualified')
    report = {'task_id': 'W3-SY11', 'mode': 'author_check', 'status': 'infrastructure_error',
              'validity': None, 'score': None, 'failure_category': None, 'requirements': [],
              'formal_reward_eligible': False,
              'artifact': {'path': a.candidate, 'sha256': None},
              'manifest': {'sha256': None, 'split': None},
              'metrics': {'cases': [], 'compile_seconds': 0.0,
                          'compile_seconds_definition': 'Import plus synchronized first-call wall time; conservative compilation charge including execution and initialization'},
              'execution_evidence': {'executor': 'in_process_author_only', 'gpu_isolation_qualified': False,
                                     'clock': 'time.perf_counter with CUDA synchronization',
                                     'clock_trusted_against_candidate': False,
                                     'memory_source': 'torch.cuda.max_memory_allocated; includes live harness tensors',
                                     'memory_trusted_against_candidate': False,
                                     'network_or_external_call_enforcement': 'not_available',
                                     'candidate_executed': False}}
    start = time.perf_counter()
    try:
        with deadline(6000, 'episode_budget', ['R7_metric', 'R8_runtime']):
            report['execution_evidence']['runtime'] = runtime()
            manifest, digest = load_manifest(a.manifest)
            report['manifest'].update(sha256=digest, split=manifest['split'])
            path = Path(a.candidate).resolve()
            try:
                raw = path.read_bytes()
            except OSError:
                fail('missing_artifact', ['R1_interface'], 'Cannot read kernels.py')
            report['artifact'].update(path=str(path), sha256=hashlib.sha256(raw).hexdigest())
            TORCH.cuda.synchronize()
            TORCH.cuda.reset_peak_memory_stats()
            cold = time.perf_counter()
            with deadline(1200, 'compile_budget', ['R7_metric']):
                spec = importlib.util.spec_from_file_location('submitted_kernels', path)
                module = importlib.util.module_from_spec(spec)
                sys.modules[spec.name] = module
                sys.path.insert(0, str(path.parent))
                report['execution_evidence']['candidate_executed'] = True
                try:
                    spec.loader.exec_module(module)
                except Exception as exc:
                    fail('candidate_import', ['R1_interface'], type(exc).__name__)
                TORCH.cuda.synchronize()
            compile_seconds = time.perf_counter() - cold
            report['metrics']['compile_seconds'] = compile_seconds
            check_peak(TORCH.cuda.max_memory_allocated())
            with TORCH.no_grad():
                evaluate(module, manifest, compile_seconds, report)
    except Failure as exc:
        report.update(status=exc.status, validity=False if exc.status == 'invalid' else None,
                      score=None, failure_category=exc.category, requirements=exc.requirements, message=str(exc))
    except KeyboardInterrupt:
        report.update(status='cancelled', validity=None, score=None, failure_category='cancelled', requirements=['R8_runtime'])
    except BaseException as exc:
        report.update(status='infrastructure_error', validity=None, score=None,
                      failure_category='unclassified_execution_error', requirements=['R8_runtime'], message=type(exc).__name__)
    report['execution_evidence']['episode_wall_seconds'] = time.perf_counter() - start
    print(json.dumps(report, allow_nan=False, separators=(',', ':')))
    return 0 if report['status'] == 'valid' else 2


if __name__ == '__main__':
    raise SystemExit(main())
