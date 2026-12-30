# Fast checkpoints that actually resume training

Contract version 0.1.1. Checkpoint file bytes are aggregated by the median of the three repetitions; variable-size lossless encodings are legal.

## Submission interface

Submit `/submission/candidate.py`, exporting:

```python
save_checkpoint(state, directory) -> None
load_checkpoint(directory, map_location) -> state
```

Imports must not start training, launch background work, or perform checkpoint operations. Use a main guard for optional command-line behavior. Dependencies are the frozen installed PyTorch 2.7.1 / CUDA 12.8, Triton 3.3.1, NumPy, and Python standard library. Evaluation performs no installations or network access. NumPy and Python are those supplied by the immutable base image; no separately selected NumPy version is specified.

`state` is a nested mapping/list/tuple containing string or integer keys, `None`, booleans, integers, floats, strings, NumPy arrays, and CPU or CUDA PyTorch tensors. Preserve structure, types, and values exactly. Do not mutate the input, including its tensors. Support general states of this form, not just known workloads. All lossless encodings are allowed; lossy precision changes are forbidden.

Actual training checkpoints contain the model state dictionary, AdamW optimizer state dictionary, scheduler state dictionary, Python RNG state, NumPy RNG state, PyTorch CPU RNG state, RNG state for every visible CUDA device, and completed step. Do not assume a fixed seed or regenerate these values from workload identifiers.

Save into the supplied directory. Return only after all checkpoint files are closed and their contents and directory entries are durable. No background writes, network access, or external checkpoint files are allowed. All information needed for recovery must be in this directory. The evaluator independently flushes the checkpoint recursively after return, includes that work in save timing, and rejects links escaping the checkpoint root.

Load runs in a fresh Python process with only the checkpoint directory and requested `map_location` (normally `cuda:0`), not the original state or its generation seed. Model and optimizer tensors must recover on the requested device as appropriate. RNG tensors must remain valid inputs to the respective RNG restoration APIs. In particular, CPU RNG state and CUDA RNG-state byte tensors returned by PyTorch's RNG getters are host data, not model parameters. The starter preserves originally CPU storages and relocates originally CUDA storages to the requested location.

## Genuine training recovery

The evaluator constructs a CUDA float32 Sequential network with `depth` hidden Linear + GELU + Dropout(0.1) blocks of hidden width `width`, followed by a Linear layer with 16 outputs. It uses AdamW with learning rate `3e-4`, betas `(0.9, 0.999)`, weight decay `0.01`, `foreach=False`, and `fused=False`; StepLR uses step size 2 and gamma 0.8.

Training runs four steps before checkpointing. Every step uses genuinely random CUDA inputs of batch size 32 and random CUDA targets with 16 outputs, together with deterministic contributions from Python and NumPy RNG draws, so all recorded RNG streams matter. These are explicitly controlled synthetic training data. There is no claim about model quality.

An uninterrupted branch continues three steps. A fresh recovery worker constructs the same architecture, optimizer, and scheduler, loads their state, restores ALL RNG streams AFTER construction, and continues the identical three steps. Deterministic algorithms and `CUBLAS_WORKSPACE_CONFIG` are required.

Validation compares checkpoint structure and exact values after CPU mapping, resumed losses exactly or with absolute tolerance `1e-7`, and all final model and optimizer tensors exactly. Saving weights alone, dropping optimizer state, losing scheduler state, altering RNG, or changing numerical precision fails. Input state must remain untouched.

## Workloads

Public development cases:

| width | depth | seed |
| ---: | ---: | ---: |
| 768 | 4 | 1231 |
| 1024 | 6 | 3251 |
| 1536 | 4 | 6571 |

Private evaluation uses separate frozen cases from the same documented family. Supported widths are 512 through 2048 and depths are 3 through 8. Training tensors are genuinely random, not blank or all-zero compression fixtures. No hidden dataset assets are needed.

Every case uses three paired baseline/candidate save/load repetitions, with order alternating. Each save uses a unique empty directory. Its save process closes and terminates before fresh-process loading, preventing inherited-memory recovery. Deterministic continuation is checked once per case; repeated I/O should not unnecessarily repeat heavy training. The evaluator's full suite is the default; `--limit-cases` is reserved for targeted development/debugging and is not equivalent to full evaluation.

## Measurement and score

The baseline is conventional `torch.save(state, path)` with file flush, file `fsync`, and directory `fsync`, followed by fresh-process `torch.load(..., weights_only=False, map_location=...)` and valid training recovery. It must not be artificially slowed.

For each implementation and case, take the median of the three measured save-plus-load durations. Per-case native checkpoint efficiency is:

```
(baseline_save_plus_load_median / candidate_save_plus_load_median) ** 0.7
    * (baseline_file_bytes / candidate_file_bytes) ** 0.3
```

The suite metric is the geometric mean over cases. It is unclipped; higher is better. File size is the actual sum of regular-file bytes and must be positive. Scores and file sizes are not supplied by the candidate.

Save timing includes CUDA synchronization, actual device-to-host transfers, serialization, flush/fsync of all checkpoint files, and the evaluator's recursive durability enforcement. Load timing is measured inside the fresh worker around loading and CUDA synchronization only. Process startup, source import, resumed training, and state validation are excluded from load time and reported separately.

Reports must include raw save/load times, file bytes, recovered equality, resumed losses, filesystem and runtime information, and physical-I/O limitations. Reads are warm OS-cache reads by design. There is no privileged cache dropping and no cache-cold claim.

## Resources and evaluation status

The allocated runtime is one H100 or RTX PRO 6000 GPU, eight CPUs, 32768 MiB RAM, and 32768 MiB disk. The total episode budget is 7200 seconds: 6000 for the agent and 1200 for verification. These are allocation requirements, not a statement that hardware has been observed or timing measured.

The current direct executor is not a qualified sandbox: candidate code and evaluation logic share a worker process. Reports must label `isolated=false` and `formal_reward_eligible=false`. Valid available execution still yields real native metrics. Missing GPU or unavailable filesystem is infrastructure failure with a null metric; illegal checkpoints are invalid outcomes, not infrastructure failures.

Difficulty is unmeasured. Run `python /opt/task/evaluate.py --candidate /submission/candidate.py --manifest /opt/task/public_cases.json --output /tmp/checkpoint-result.json` for development scoring. The separate verifier applies the same protocol to its private workload manifest; candidate output is not an authoritative score.
