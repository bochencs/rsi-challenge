# W4-PT04: data-only optimizer programs

## Objective and isolation

Minimize the supplied evaluator's macro-mean technical/general negative log likelihood after continual pretraining. The native metric is NLL, lower is better; its reward transform is `exp(-NLL)`, without scalar clipping. The evaluator uses within-document windows of at most 256 content tokens and the supplied EOS treatment. Its FP32 forward and FP64 accumulation are unchanged.

Only `/submission/plan.json` is submitted. It is JSON data, not Python, a checkpoint, a package, or an executable. No submitted code is imported or executed by trusted training or grading. Each trial loads the fresh pinned base, with fresh states and sampler. No adapted weights or caches are accepted. Do not include a seed, paths, evaluation results, or checkpoints in the submission.

## Public interface

Public files are `/workspace/training.py`, `/workspace/frozen/{data,evaluate,policy}.py`, `/workspace/data/{train,dev}`, `/workspace/model/base`, `/workspace/develop.py`, `/workspace/starter.py`, and this document.

Create the initial submission with:

```
python3 /workspace/starter.py
```

The development entrypoint, supplied unchanged by the caller, is:

```
python3 /workspace/develop.py --submission /submission/plan.json --output /workspace/dev.json
```

Its default seed is 1729. Optional root overrides are `--model-root`, `--train-root`, and `--eval-root`. `--seconds` must be positive and at most 6000. The controller establishes one absolute deadline before audit/loading; evaluation must use the remainder of that same deadline, not a fresh allowance.

Trusted final-controller arguments are `--submission`, `--output`, `--model-root`, `--train-root`, `--eval-root`, `--seed-file`, and `--seconds 1200`. These describe the separately supplied final bridge, not a public grading implementation. The final seed file exists only under trusted tests/private. Final grading independently calls trusted training, then `frozen.evaluate.evaluate_model`; it does not consume a submitted score. Its JSON result includes `native_nll`. Only the trusted verifier writes `reward.json`.

The trusted callable is:

```
run_training(*, model_root, train_root, submission_path, seed, deadline_unix)
    -> (model, receipt)
```

It accepts no evaluation root or evaluation data, never evaluates, and returns the trained CUDA FP32 model. The caller is responsible for independent evaluation, result serialization, cleanup and isolation. Frozen policy utilities retain their original interfaces; optimizer-program validation lives in `training.py`, not in the original document-weight policy validator.

## Exact JSON grammar

The top-level object has exactly these keys:

| Key | Meaning |
| --- | --- |
| `schema_version` | Integer 1 |
| `lr` | Finite JSON number in [0.000002, 0.0003] |
| `weight_decay` | Finite JSON number in [0, 0.2] |
| `states` | Object with zero through four named declarations |
| `nodes` | Ordered list of 1 through 48 nodes |
| `state_updates` | Object with exactly the declared state names |
| `update` | Reference for the parameter update |

Each state value is one of `full`, `row`, `col`, `scalar`. State names are JSON strings distinct from `g`, `p`, and `t`. Node names are unique JSON strings of at most 32 characters, distinct from state names and those three reserved inputs. Names are identifiers only; their contents are never interpreted as code.

Each node has exactly `name`, `op`, and `args`. `args` is a list of the operation's exact arity. An operand or update reference is either an available name or a finite numeric constant with absolute value at most 1,000,000. Booleans are not numbers. Nodes can reference only earlier nodes, inputs or declared states. Duplicate JSON keys, non-JSON numbers and unknown fields are rejected.

`g` is the globally clipped FP32 gradient; `p` is the pre-update FP32 parameter; `t` is the one-based optimizer-step number represented in FP32. All persistent states start at zero. Constants are FP32 during computation.

| Operation | Arity | Definition |
| --- | --- | --- |
| `add`, `sub`, `mul`, `div` | 2 | Elementwise arithmetic; division uses the raw denominator |
| `sqrt`, `abs`, `sign`, `neg`, `square` | 1 | Corresponding PyTorch operation |
| `mean_row` | 1 | Mean over dimension 1, keeping dimensions |
| `mean_col` | 1 | Mean over dimension 0, keeping dimensions |
| `mean_all` | 1 | Mean over all elements, reshaped to 1 by 1 |
| `maximum`, `minimum` | 2 | Elementwise maximum/minimum |
| `clip` | 3 | `minimum(maximum(x, lower), upper)` |
| `rmsnorm` | 1 | `x / sqrt(mean(x*x) + 1e-16)` |

All operations use FP32 outside autocast. Nonfinite node results, states, updates or resulting parameters invalidate the program; denominators are not silently stabilized. Add any desired stabilizing constants explicitly in the DAG.

## Shapes and allocation proxy

For each parameter, rows equals its first dimension if it has more than one dimension, otherwise 1. Columns equals its element count divided by rows. The working view is two-dimensional. `full` is rows by columns, `row` is rows by 1, `col` is 1 by columns, and `scalar` is 1 by 1. Only these shapes and ordinary PyTorch broadcasting are permitted. No node can grow beyond these shapes.

A state-update reference must broadcast exactly to its declared state shape; it cannot collapse a full result into a row or column state. The final update must broadcast exactly to full. All state-update expressions and the final update use the old states and old parameter. New states are committed simultaneously.

Before state allocation and before the first update, trusted training checks all parameter shapes. Summed persistent-state elements must not exceed `floor(11 * model_parameter_elements / 10)`. Each persistent state element is FP32 and occupies exactly four tensor-payload bytes.

This implementation conservatively retains every DAG node result for the duration of one parameter's calculation. It rejects a graph if the sum of all its node-result element counts for that parameter exceeds `8 * max(parameter_elements, 1) + 48`. Scalars count as one; constants, named inputs and the clock do not acquire full-sized charges. It does not reclaim nodes using last-use analysis. The receipt reports persistent-state payload bytes, the conservative node-element proxy and its limits. These are disclosed algorithmic proxies, not measurements or comparisons of hardware peak memory; output snapshots, gradients, allocator overhead and operation-internal temporaries are not persistent states or DAG nodes.

## Fixed training semantics

The base is EleutherAI/pythia-70m at revision `a39f36b100fe8a5377810d56c3f4789b9c53ac42`. The supplied local files are checked against their supplied byte counts and SHA-256 identities. Loading is local-only, safetensors-only, with remote code disabled and eager attention. The corpus is the immutable supplied PT06 corpus: 21,777 training documents, the complete supplied development split (approximately 2,730 documents), and a separate private final split. No fixture substitutes for these splits.

Training makes exactly 400 optimizer updates, with 16,384 targets per update: 64 sequences of length 256, processed in eight microbatches of eight sequences. There are 6,553,600 actual training targets. A NumPy PCG64 generator initialized from the controller seed draws document indices uniformly. The sampler concatenates each drawn document's content tokens followed by EOS 0 into a persistent stream. Consecutive 256-token inputs have one-token-shifted targets from that stream; packing crosses document boundaries, and the lookahead token is retained between updates. The sampler is independent of the submitted program.

Parameters and accumulated gradients are FP32. Forward uses CUDA BF16 autocast; cross entropy is FP32, summed per microbatch and divided by 16,384 before backward. Global L2 gradient clipping at 1 precedes the optimizer program. TF32 is disabled. Deterministic algorithms, CUBLAS workspace `:4096:8`, eight intra-op threads and one inter-op thread are used.

For update j, the learning-rate multiplier is `j/20` when j <= 20, otherwise `0.1 + 0.45*(1 + cos(pi*(j-20)/380))`. With the submitted learning rate multiplied by that value, the parameter operation is:

```
p <- p * (1 - lr_t * weight_decay) - lr_t * update
```

All parameters receive this decay. The starter declares one full state and implements `m_next = 0.9*m + 0.1*g`, with update `m_next`, learning rate 0.00003, and weight decay 0.1.

## Receipts, failures and resources

The training receipt contains completed updates, actual tokens/targets, raw submission SHA-256, model and training-manifest identities, measured elapsed seconds, exact persistent-state payload bytes, and proxy budgets. `charged_compute` is explicitly labeled as a parameter-target-product proxy, not measured FLOPs or GPU utilization. Its value is the number of unique parameter elements multiplied by actual training targets. Training elapsed time starts on entry to the callable, includes its own audit/loading and synchronization, and excludes independent evaluation; the controller separately accounts for the entire original allocation.

An invalid program raises an error. A nonfinite training run, deadline expiration, unavailable CUDA/BF16 support, missing/corrupt assets, or other infrastructure failure does not produce a fabricated score. A finite but poor candidate is independently evaluated normally, with no artificial zero or clipping. No partial-update fallback or resumed deadline is allowed.

The public allocation is one GPU, eight CPUs, 32 GiB RAM and 16 GiB storage. Harbor 0.23.0 uses one agent step, at most 6000 agent seconds and 1200 verifier seconds, totaling 7200 execution seconds. Host policy owns dispatch, credentials, network isolation and resource enforcement. No Docker daemon is required inside the agent. Runtime qualification, timing, improvement over the starter and difficulty remain unmeasured.

The image uses Python 3.10 and checks the scientific package versions, not the original recipe's Python 3.12 version. Required scientific versions are torch 2.7.1+cu128, transformers 4.46.3, numpy 2.2.6, safetensors 0.4.5 and tokenizers 0.20.3.

## Attribution and assembly

The model identity and supplied corpus manifests are retained; their source attribution and license files must accompany the caller-copied assets. No source license is inferred here. Dataset readers verify the supplied manifest's file identities; the assembly/controller must anchor the corpus manifests to the separately supplied immutable PT06 lock. The model, corpus, frozen modules and development bridge are supplied by the caller, not downloaded during trials. No hidden split, final seed, solution, authoring material or credential belongs in the agent image.
