# W4-SY04: ragged attention for mixed prefill and decode batches

Contract version 0.1.1. This amendment aligns the public starter and generation description with the independent evaluator; the numerical objective and tolerance gates are unchanged.

## Submission interface

`/submission/candidate.py` must export:

```python
attention(q, k, v, q_offsets, kv_offsets, causal=True) -> out
```

Inputs `q`, `k`, and `v` are contiguous CUDA tensors, all on the same device and with the same dtype, either `torch.float16` or `torch.bfloat16`. Their shapes are `[sum_q, Hq, D]`, `[sum_kv, Hkv, D]`, and `[sum_kv, Hkv, D]`. `Hq` is divisible by `Hkv`.

Offsets are immutable CPU int32 tensors of shape `[B+1]`, starting at zero, strictly increasing, with final entries equal to the corresponding packed totals. Both have the same batch size. Each sequence has `1 <= q_len <= kv_len`.

Return a fresh tensor with exactly the shape, dtype, and device of `q`. It must not alias any input. Do not mutate inputs. Across calls, caches may contain only shape/offset/compiled metadata, including shape-derived masks; no value-dependent tensors or computed attention results may be retained. Imports must not launch external training or access external services.

## Exact semantics

For sequence `b`, query head `h` uses KV head `h // (Hq // Hkv)`. In FP32, scores are `q @ k.T / sqrt(D)`. For causal attention, key index `j` is allowed iff `j <= i + kv_len - q_len`. This is **right-aligned** causality. No sequence can attend to another sequence. Noncausal attention uses every key in its sequence.

The result is the FP32 softmax of masked scores multiplied by FP32 values, then cast to the input dtype. The independent oracle disables TF32. An exact implementation may use fused kernels or batching. Token dropping, local windows, and approximate attention are not permitted.

All elements must be finite. Full-element comparison against the oracle cast to input dtype must satisfy both:

| dtype | absolute tolerance | relative tolerance | normalized RMSE ceiling |
| --- | ---: | ---: | ---: |
| fp16 | 0.01 | 0.01 | 0.003 |
| bf16 | 0.06 | 0.04 | 0.012 |

The elementwise condition is `abs(out-ref) <= atol + rtol*abs(ref)`. Normalized RMSE is `sqrt(mean((out-ref)^2) / (mean(ref^2) + 1e-12))`. Inputs are checked for preservation. Different values at identical shapes are checked before and after timing.

## Workloads

All data are explicitly controlled synthetic data, not real production traces. Independent seeded standard-normal samples are used for Q, K, and V. Q/K have per-sequence scale factors uniformly sampled in `[0.5, 2]`; V has per-head factors in that interval. No production representativeness claim is made.

Each public row below is evaluated in both dtypes. The public evaluator embeds this frozen public manifest; no download or data artifact is needed.

| index | name / scoring family | Q lengths | KV lengths | Hq / Hkv / D | causal |
| --- | --- | --- | --- | --- | --- |
| 0 | prefill-gqa / prefill | 128,256,512,1024 | same | 8 / 2 / 64 | yes |
| 1 | prefill-mha / prefill | 63,128,255,512,96,384,768,1024 | same | 8 / 8 / 64 | yes |
| 2 | prefill-wide / prefill | 257,1536 | same | 16 / 4 / 128 | yes |
| 3 | decode / decode | sixteen ones | 64,96,128,192,256,384,512,640,768,896,1024,1152,1280,1536,1792,2048 | 8 / 2 / 64 | yes |
| 4 | chunk-decode / decode | 1,2,4,8 | 257,512,1023,2048 | 16 / 4 / 128 | yes |
| 5 | cross / cross | 16,32,64,128 | 129,257,513,1025 | 8 / 2 / 64 | no |

Exact public seeds and changed-value seeds are the `seed` and `changed_seed` fields in `public_cases.json`, shared by both dtypes. Samples use a local CUDA PyTorch generator. Each timing repetition uses ten distinct input sets with seeds `seed + 10000 + 100*rep + j`, where `rep` is 0..4 and `j` is 0..9. Post-timing checks use `seed` and `changed_seed + 7919`. Generation and oracle computation are outside invocation timing.

Hidden cases use new shapes and seeds within the supported public families: B 1..32, query lengths 1..2048, KV lengths 1..4096, total Q <=8192, total KV <=32768, Hq in {8,16}, Hkv in {2,4,8,16} dividing Hq, and D in {64,128}. All interface constraints still apply. Hidden exact arrays and seeds are private. Implementations must handle non-power-of-two lengths without requiring full padding to 4096.

## Baseline and metric

The public starter's `attention` is the strong conventional baseline: a loop over segments calling `torch.nn.functional.scaled_dot_product_attention(..., enable_gqa=True)`. Prefill uses `is_causal=True`. Single-query decode requires no mask. Longer right-aligned chunks use an explicit boolean causal mask. Cross-attention has no mask. The baseline creates the chunk mask per call and concatenates segment outputs. The public starter is the same implementation. This is not a naive FP32 matmul performance baseline.

For each case, use three warmup calls per implementation, then five paired repetitions of ten calls each. Alternate baseline-first and candidate-first order by repetition. Synchronize CUDA immediately before and after each ten-call block and measure with `perf_counter`. Each block duration divided by ten is a per-call latency. The case latency is the median of its five block measurements; speedup is baseline median divided by candidate median.

Within each scoring family, take the geometric mean of case speedups, including both dtypes. The native score is the geometric mean of the three family results, giving prefill, decode/chunked decode, and cross-attention equal weight. Higher is better; the native score is unclipped. A score is emitted only after every evaluated case passes correctness, mutation, aliasing, and resource checks. The development JSON `reward` equals the native score on success and is null otherwise; it is not a final isolated reward receipt.

Compilation/first use is measured and reported separately, is charged to the episode, and is excluded from steady-state timing. Input creation, oracle execution, and comparisons are not timed as candidate invocations. CPU offset handling inside `attention` is timed; caching offset/shape metadata is legal. Peak transient CUDA allocated memory above the live fixed allocations immediately before an invocation/block must be <=8 GiB. The evaluator reports first-call and timed-block transient peaks and timing variation. This is allocated memory, not allocator reserved memory.

Runtime target: one H100 or RTX PRO 6000 GPU, 8 CPUs, 32768 MiB RAM, and a host-enforced 7200-second episode. PyTorch 2.7.1, CUDA 12.8, and Triton 3.3.1 are fixed. No evaluation-time pip, downloads, external model calls, or Docker inside the agent. All implementation files needed at final execution must be exported in `/submission`; compiled caches must be rebuildable.

## Public development evaluation

Run `python /opt/task/evaluate.py --candidate /submission/candidate.py --manifest /opt/task/public_cases.json --output /tmp/attention-result.json`. The independent public evaluator supplies its own FP32 oracle and conventional SDPA baseline. Each timed call uses a fresh input value set, and all outputs are checked outside the measured interval.

The separate verifier runs the same protocol on its private manifest. Current GPU execution is direct and shares process state with candidate code; results explicitly report `isolated=false` and `formal_reward_eligible=false`. Missing hardware or assets produce infrastructure/null outcomes; incorrect candidate outputs are separate invalid outcomes. This limitation does not prevent real machine measurements.

The total episode allocation is 7200 seconds: 6000 for the agent and 1200 for final verification.
