# Causal request scheduling

Implement `Scheduler(config).schedule(observation)` in `candidate.py`. Each callback returns a list of `{id: int, tokens: int}` actions. Start a fresh scheduler for each trace. The configuration is the fixed `CONFIG` mapping in `evaluate.py`; it is identical on development and final evaluation.

An observation contains `now_ms`, unfinished requests that have already arrived, and `completed_since_last_callback`. Each unfinished request exposes only `id`, `arrival_ms`, `prompt_tokens`, `prefill_done`, `generated_tokens`, `last_token_ms`, and `first_token_ms`. Completed records additionally expose their actual response length and finish time, which may be used for online estimation. Future arrivals and unfinished response lengths are never supplied to the callback. Do not read trace files or other processes to obtain them.

An action advances prefill by the smaller of `tokens` and the remaining prompt length. Once prefill is complete, an action must have `tokens=1` and emits one response token. A request appears at most once per batch; prefill and decode cannot occur in the same batch for that request. Actions must select pending requests and use positive integer token counts. Empty actions with pending work are invalid. When there is no pending work, time automatically advances to the next arrival.

A batch may contain at most 64 sequences and consume at most 1024 prefill/decode tokens. A request occupies its processed prompt plus emitted output, rounded up to blocks of 16 tokens. Total cache capacity is 65,536 tokens. The scorer reserves all post-batch occupancy before releasing completed requests. Eviction and dropping requests are not supported. The known response-length upper bound is 1024; each actual length is hidden until completion.

All selected operations complete at the batch end. The simulated duration in milliseconds is:

```
0.2 + 0.015 * total_prefill_tokens + 0.08 * decode_requests
    + 0.000002 * sum(context_length_before_decode)
```

Arrivals during a batch appear at the next decision. Completing prefill emits no token. The first decode emits the first token. A request ends after its hidden response length, and its cache is then released. This is a fixed simulated service model, not measured GPU throughput.

The request arrival times and token lengths come from BurstGPT. Source identities and exact selected rows are in `data/provenance.json`. Prompt lengths are 16–4096 and response lengths 1–1024. Each trace contains 256 requests; its original arrival span is shifted to zero and linearly scaled to 4, 8, or 16 seconds. Lengths are not clipped. Development and final use disjoint source rows. The final suite uses the same documented configuration.

For each request, TTFT is the time from arrival to its first emitted token. Its maximum gap is the largest interval between consecutive emitted tokens, or zero for a one-token response. The trace loss is:

```
0.5 * mean(log1p(TTFT / 2000))
+ 0.5 * mean(log1p(maximum_gap / 50))
```

Lower loss is better. The native score is the geometric mean of conventional-baseline loss divided by candidate loss across traces. Every request must complete within the stated batch/cache rules. The conventional baseline protects decode, then uses FCFS prefill chunks of at most 256 tokens; admission reserves each prompt plus the known maximum response length. The public starter is this same implementation. Results include raw losses, latency quantiles, SLO violations, completed token counts, cache use, and callback time. Python callback overhead is reported separately and does not alter simulated service cost.

Run `python /opt/task/evaluate.py --candidate /submission/candidate.py --data /opt/task/data/dev.json --output /tmp/serving-result.json`. Submit all supporting source under `/submission`. No network or additional data is available during evaluation. The total allocation is 7200 seconds: 6000 for the agent and 1200 for final verification, with eight CPUs and 8 GiB RAM. Each trace has a 600-second wall-clock and two-million-decision cap; each policy reply must arrive within ten seconds.

The evaluator runs policy callbacks in a fresh JSONL subprocess, passing causal observations only. This draft shares the host UID and is not an adversarial filesystem boundary. Results state `isolated=false` and `formal_reward_eligible=false`. Missing assets are infrastructure/null outcomes; invalid actions are separate candidate failures. Difficulty remains unmeasured until frontier-model trials exist.

Each policy worker starts Python random and NumPy (when installed) at seed zero, with PYTHONHASHSEED=0. The current protocol uses one seeded policy run per trace. Policy callback wall time is diagnostic; the recorded reference is deterministic.

Deployment: policy callbacks run in a fresh chroot and separate UID with only submitted files, fixed numerical libraries, and causal JSON messages. Trace files, grader state, and prior workers are absent. The simulator, trace rows, configuration, seeds, native score and original time allocations are unchanged. Callback overhead remains diagnostic. This boundary replaces the earlier same-UID draft limitation; formal release qualification is not claimed.
