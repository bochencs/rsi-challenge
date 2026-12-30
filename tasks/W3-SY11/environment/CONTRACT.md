# Fused training kernels across changing shapes

## Deliverable and runtime

Export the following functions from `/submission/kernels.py`:

```python
rmsnorm_residual(x, residual, weight, eps) -> (y, sum_out)
swiglu_backward(a, b, dy) -> (y, da, db)
cross_entropy_backward(logits, targets) -> (losses, grad)
```

Inputs are contiguous CUDA tensors on one device. Floating inputs within an invocation have the same dtype, either `torch.float16` or `torch.bfloat16`. Targets have dtype `torch.int64`. Returned tensors must have the specified shape, dtype, and input device. Inputs must not be mutated; outputs must not alias inputs. Compute fresh results on every call, including when values change without a shape or allocation change. Caching compiled kernels and metadata is allowed; caching answers by values or pointers is not. No network or external service calls are allowed.

The runtime is frozen to PyTorch 2.7.1, CUDA 12.8, and Triton 3.3.1, supplied by the pinned image. The Docker build verifies these versions rather than installing packages. Execution uses one NVIDIA H100 or RTX PRO 6000 GPU, eight CPUs, and 32768 MiB host RAM. The task budget is 6000 seconds including compilation. 

## Numerical semantics

All formulas below use float32 intermediates and accumulation. Cast only the indicated outputs back to the input dtype.

For RMSNorm, `x` and `residual` have shape `[M,D]`, and `weight` has shape `[D]`. `eps` is either `1e-5` or `1e-6`:

```python
s = x.float() + residual.float()
r = torch.rsqrt((s * s).mean(dim=-1, keepdim=True) + eps)
y = (s * r * weight.float()).to(x.dtype)
sum_out = s.to(x.dtype)
```

Both outputs have shape `[M,D]`. Normalize the unrounded float32 sum, not the returned low-precision `sum_out`.

For SwiGLU, `a`, `b`, and `dy` have shape `[M,D]`:

```python
af, bf, gf = a.float(), b.float(), dy.float()
sig = torch.sigmoid(af)
silu = af * sig
y = (silu * bf).to(a.dtype)
da = (gf * bf * sig * (1 + af * (1 - sig))).to(a.dtype)
db = (gf * silu).to(a.dtype)
```

All three outputs have shape `[M,D]` and the input dtype.

For cross entropy, `logits` has shape `[M,V]`, and `targets` has shape `[M]`, with every label in `[0,V)`:

```python
z = logits.float()
rows = torch.arange(z.shape[0], device=z.device)
logp = z - torch.logsumexp(z, dim=-1, keepdim=True)
losses = -logp[rows, targets]
grad = torch.softmax(z, dim=-1)
grad[rows, targets] -= 1
grad = grad.to(logits.dtype)
```

`losses` has shape `[M]` and dtype `torch.float32`. `grad` has the shape and dtype of `logits`. Use natural logarithms and no batch-mean normalization. Compute stably for extreme finite logits.

## Public cases and correctness

These controlled numerical workloads are explicitly synthetic. Public shape cases, each evaluated with both floating dtypes, are:

| Operator | Shapes |
|---|---|
| RMSNorm `(M,D)` | `(1024,768)`, `(2048,2048)`, `(256,4096)`, `(17,1537)` |
| SwiGLU `(M,D)` | `(512,2048)`, `(2048,1024)`, `(128,11008)`, `(19,3073)` |
| Cross entropy `(M,V)` | `(64,8192)`, `(128,32000)`, `(17,32003)`, `(256,4096)` |

Evaluation must use frozen input manifests, including their seeds and generation rules, rather than regenerating inputs opportunistically. The public manifest is `/app/public_cases.json`. Supported ranges are `M=1..4096`, feature dimension `D=256..16384`, and vocabulary size `V=2048..50000`. The implementation must support changing shapes and values, including non-power-of-two dimensions, cancellation, mixed scales, near-zero inputs, and large magnitudes. Exact private cases and seeds are not public artifacts.

Independent eager float32 formulas above are the numerical oracle. Compare complete tensors, check shapes/dtypes/devices and finiteness, and verify that every input remains unchanged. For RMSNorm and SwiGLU outputs, tolerances are fp16 `atol=0.01, rtol=0.01` and bf16 `atol=0.06, rtol=0.04`. CE losses use `atol=0.003, rtol=0.001`; CE gradients use fp16 `atol=0.0005, rtol=0.01` and bf16 `atol=0.003, rtol=0.04`. Correctness checks must also use altered values with unchanged shapes before and after timing.

## Measurement and admission

The baseline is conventional eager PyTorch, as provided in the starter. After correctness checks, use five warmup invocations per case, then five paired baseline/candidate repeats of twenty invocations. Alternate timing order, synchronize CUDA immediately before and after each timed group, and use independent `perf_counter` measurements. Use median per-case latency; aggregate speedup by geometric mean over cases within each operator, then geometric mean over the three operator scores. Do not clip speedups. Compilation is excluded from steady-state latency but must be reported separately as `compile_seconds`; whole-suite compilation is capped at 1200 seconds and remains within the 6000-second episode budget. Candidate peak CUDA allocated memory must be recorded and must not exceed 24 GiB. Report memory and clock trust status explicitly rather than asserting trusted control.

Run `python /app/evaluate.py --author-check --candidate /submission/kernels.py` for development measurements. This development checker executes candidate code in-process and is not a formal isolated score. The separate verifier runs the same numerical protocol on frozen private cases and exports the native metric. Its current GPU execution boundary is not qualified against hostile candidate code; this limitation is recorded with results.
