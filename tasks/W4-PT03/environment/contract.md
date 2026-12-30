# Continual-pretraining contract

## Objective and isolation

Submit only `/submission/plan.json`. The trusted implementation loads a fresh local base model, creates a fresh optimizer and sampler, and trains according to this JSON. Submitted Python, executables, checkpoints, model files, caches, and reported scores are not used. There is no continuing from a previous trial or exporting a trained checkpoint for final submission.

The native metric is the supplied evaluator's aggregate NLL, lower being better. Reward is `exp(-NLL)`, with no scalar clipping. Evaluation is independent of training: the controller calls `training.run_training`, then the unchanged `frozen.evaluate.evaluate_model`. The training function never receives evaluation paths or data and never evaluates the model. Meaningfully poor plans receive their measured poor result. Infrastructure errors, invalid plans, nonfinite computation, and deadline expiry are errors, not fabricated zero scores.

## Local public assets

| Path | Purpose |
| --- | --- |
| `/workspace/training.py` | Trusted training implementation, also copied unchanged into verification |
| `/workspace/frozen/data.py` | Unchanged content-token dataset reader |
| `/workspace/frozen/evaluate.py` | Unchanged evaluator |
| `/workspace/frozen/policy.py` | Unchanged original utility module |
| `/workspace/model/base` | Pinned, local-only Pythia base and tokenizer assets |
| `/workspace/data/train` | Complete immutable PT06 training split: 21,777 documents |
| `/workspace/data/dev` | Complete original public development split, approximately 2,730 documents; its manifest is authoritative |
| `/workspace/develop.py` | Caller-supplied independent development bridge |
| `/workspace/starter.py` | Writes a valid initial data-only plan |

Original source attribution, manifests, and licenses remain with the copied assets. Do not replace these assets with a sample. No model or corpus downloads occur during trials. Final evaluation data and the final seed are private and are not present in this image. Dataset checksums are audited using the unchanged reader; the controller supplies the immutable asset roots. Model file sizes and SHA-256 values are checked against the supplied revision pins.

The original `frozen.policy.validate_policy` and `load_policy` describe a different, historical schema. They are not this task's submission entrypoint. This task's parser and validator are `training.load_submission` and `training.validate_submission`. The frozen module remains unchanged for its shared JSON, hashing, and assertion utilities.

## Submission schema

The top-level object has exactly these keys:

```json
{
  "schema_version": 1,
  "stages": [
    {
      "updates": 400,
      "sequence_length": 256,
      "packing": true,
      "length_weights": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    }
  ]
}
```

`schema_version` is integer 1. `stages` contains 1 through 12 objects, each with exactly the four illustrated keys. `updates` is a positive integer, with total updates in 1 through 800. Booleans are not integers for validation. `sequence_length` is one of 64, 128, 256, 512. `packing` is a JSON boolean. `length_weights` contains exactly eight JSON numbers, converted to finite FP64 values, each between 0 and 100 inclusive, with positive sum. Duplicate JSON keys, NaN, infinity, and extra fields are rejected. No submitted field controls the seed, optimizer, domain ratio, model, paths, deadline, or evaluation.

The eight buckets use document `usable_target_count` and are `[1,64)`, `[64,128)`, `[128,256)`, `[256,512)`, `[512,1024)`, `[1024,2048)`, `[2048,4096)`, `[4096,infinity)`. For each draw, bucket mass is its submitted weight times its number of eligible documents. Empty buckets contribute zero mass. At least one nonempty bucket must have positive mass in each stage. After selecting a bucket, select a document uniformly within it. Sampling is with replacement. There is no additional domain weighting. Document order is the reader's audited ID order. Sampling uses a fresh NumPy PCG64 generator seeded by the trusted controller.

## Sequences and accounting

Every optimizer update uses exactly 64 sequences and eight microbatches of eight sequences. All sequences in an update use the stage's length `L`.

With `packing=false`, draw one document per sequence and choose an offset uniformly from its real content-token positions. Use at most `L+1` consecutive tokens, ending with EOS if the document ends. Inputs and next-token labels stay within that document. Right padding has zero attention mask, and its labels do not contribute to loss. The final real content token predicts EOS. The number of predictions is `min(L, document_length-offset)`.

With `packing=true`, draw the first document and choose a uniform real-token starting offset. Concatenate its remaining real content and EOS, then additional independently drawn documents from their beginning, each followed by EOS, until `L+1` tokens are available. Truncate to that length and use the first `L` tokens to predict the last `L`. Cross-document next-token loss is enabled, including EOS-to-next-document transitions. All `L` inputs have attention mask one. EOS is token ID 0; padding is not fabricated content.

Charge `64 * L * (384 + L)` per optimizer update, independently of padding. The total charge must not exceed **4,194,304,000**. This is a declared compute proxy, not measured FLOPs or wall time. The maximum actual prediction count is **13,107,200**. Validation checks the planned upper bound, and training also checks actual counts. It is not necessary to exhaust either cap. Lower use is recorded honestly and does not receive special compensation.

## Fixed numerical rules

The base is `EleutherAI/pythia-70m`, revision `a39f36b100fe8a5377810d56c3f4789b9c53ac42`, loaded locally with safetensors, no remote code, and eager attention. Parameters are FP32. Training forward uses CUDA BF16 autocast; cross entropy is FP32. TF32 is disabled. CUDA and BF16 support are required; there is no CPU fallback. Deterministic algorithms are enabled, cuDNN benchmarking is disabled, and `CUBLAS_WORKSPACE_CONFIG=:4096:8` is used.

AdamW trains all parameters with betas `(0.9,0.95)`, epsilon `1e-8`, weight decay `0.1`, `fused=false`, and `foreach=false`. Global gradient L2 norm is clipped to 1 with nonfinite errors enabled. Each microbatch contributes its FP32 cross-entropy sum divided by the actual nonpadding target count across the whole 64-sequence update. There is no additional division by eight.

Set LR before each update, using `p = cumulative_charge_including_this_update / 4194304000`. For `p <= 0.05`, LR is `3e-5 * p / 0.05`. Otherwise it is `3e-6 + 0.5*(3e-5-3e-6)*(1+cos(pi*(p-0.05)/0.95))`. The denominator is the fixed cap, not the submitted plan's total charge.

Pinned scientific packages are torch `2.7.1+cu128`, transformers `4.46.3`, NumPy `2.2.6`, safetensors `0.4.5`, and tokenizers `0.20.3`. The image uses Python 3.10, not the original recipe's Python 3.12.11. Runtime checks enforce the scientific package versions, not an exact Python patch version.

## Training and independent evaluation interface

```python
model, receipt = training.run_training(
    model_root=model_root,
    train_root=train_root,
    submission_path=submission_path,
    seed=trusted_seed,
    deadline_unix=original_absolute_deadline,
)
```

The returned model remains on CUDA with FP32 parameters. The receipt includes completed `updates`, `actual_tokens` (real next-token predictions including EOS targets), `charged_compute`, `elapsed_seconds`, and the SHA-256 of the exact parsed submission bytes. It also records per-stage accounting and audited asset identities. It contains no evaluation result or reward and does not disclose the controller seed. All planned updates must complete; timeout or numerical failure does not return a shortened successful trial.

The deadline is the original controller deadline, not a renewable training allowance. The controller establishes it before audit/loading and retains it for evaluation and cleanup. Training checks both that wall-clock deadline and a monotonic equivalent derived once at function entry. The controller separately enforces the complete allocation. The same deadline must be used by independent evaluation. The unchanged evaluator performs within-document windows of at most 256 real targets, FP32 forward and CE, FP64 token summation, and the macro mean of technical/general token NLLs.

Create the starter with `python3 /workspace/starter.py`. Its plan is 400 updates at length 256, packed, with all eight weights equal to one; it is a real baseline, not zero-update base evaluation.

Development command:

```text
python3 /workspace/develop.py --submission /submission/plan.json --output /workspace/dev.json
```

The caller-supplied development bridge uses seed 1729 by default, supports optional model/train/evaluation root paths, and accepts `--seconds` up to 6000. It must use this task's training interface, then independent frozen evaluation; historical fixed-recipe bridges are not compatible.

The trusted final bridge accepts `--submission`, `--output`, `--model-root`, `--train-root`, `--eval-root`, `--seed-file`, and `--seconds 1200`. Final paths are under `/tests`, with training data at `data/train`, the base at `model/base`, final data at `private/final`, and the seed at `private/seed.json`. The seed is a trusted controller input, never a submission field. Its JSON result includes the independent evaluation artifact and `native_nll`; only the trusted verifier writes `reward.json`. No submitted score is consumed.

## Resources and status

Harbor 0.23.0 uses one step: agent allocation 6000 seconds, verifier allocation 1200 seconds, total 7200 seconds. Requested resources are one GPU, eight CPUs, 32 GiB memory, and 16 GiB storage. No Docker-in-agent, Compose, native multistep, or network-dependent verification is required. The host owns dispatch, credentials, budgets, and isolation. GPU integration, runtime, memory/storage fit, training quality, and task difficulty have not been measured or qualified here.
