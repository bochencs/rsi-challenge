# W4-PT02: duplicate-aware continual pretraining

## Objective and assets

Choose document-sampling weights to improve held-out language modeling after a fixed continual-pretraining run. The training pool contains every document in the original 21,777-document PT06 training corpus plus author-controlled exact copies and overlapping token excerpts. This is deliberately controlled training redundancy, not a claim about natural duplicate prevalence and not synthetic language generation. Public development and private final evaluation retain the original immutable PT06 splits; neither is generated from training families.

Training data are at `/workspace/data/train`, public development data at `/workspace/data/dev`, and the fresh base model at `/workspace/model/base`. The supplied frozen dataset reader defines the on-disk format. Weights follow the strictly sorted row order in `documents.jsonl`, not source identifiers. Public document IDs, group IDs, and source-row IDs are opaque row identities, not family labels. Source attribution and license notices accompanying the original assets continue to apply; this task does not relicense them.

The model is EleutherAI/pythia-70m, revision `a39f36b100fe8a5377810d56c3f4789b9c53ac42`. Loading is local-only, with safetensors, eager attention, and no remote code. Trusted training checks the supplied model-file checksums. No model download, tokenizer download, or external service is needed at execution time.

## Submission

Write `/submission/plan.json` as a JSON object with exactly these fields:

```
{"schema_version": 1, "weights": [1.0, 1.0]}
```

The example illustrates the format only: the actual array must contain exactly one number per training document. `schema_version` must be integer 1. Each weight must be a finite JSON number in `[0,100]`, and total mass must be positive. Booleans, duplicate object keys, extra fields, non-JSON numeric constants, and files exceeding 16 MiB are rejected. Zero weights are allowed. Multiplying all weights by a common positive factor does not change the distribution, provided bounds still hold.

Only this data file is an input to trusted training. Submitted Python, model states, caches, receipts, and claimed scores are not execution inputs and do not count as evaluation evidence. The uniform-weight starter is a valid baseline, not an untrained-base control.

## Fixed sampling method

The trusted sampler uses NumPy `Generator(PCG64(seed))`, freshly initialized on every trial. Weights are normalized directly as FP64 document probabilities. There is no implicit multiplication by document length, domain mass, or a phase-dependent schedule. Normalization uses the supplied frozen `normalized_distribution` implementation.

For each sequence, draw an initial document by one `rng.random()` and right-sided CDF search. Draw its initial content offset uniformly with `rng.integers(0, document_length)`. Append that document's suffix followed by EOS token 0. If fewer than 257 tokens have been collected, draw another document by the same CDF procedure and append its entire content from offset zero followed by EOS. Repeat until 257 tokens are available, truncate, and form the 256 inputs and their one-token-shifted targets. Start a new independent sequence with a new initial document and offset. Sampling is with replacement. Both content and inserted EOS targets count toward the fixed training budget.

Each update constructs 64 sequences in sequence order, then processes eight consecutive microbatches of eight sequences. No evaluation examples enter the sampler or training callable.

## Fixed optimization and numerical semantics

Every trial starts from the pinned fresh base, with a fresh AdamW optimizer and sampler. There are exactly 400 updates and 6,553,600 targets: 64 sequences times 256 targets times 400 updates. No shortened training, continuation checkpoint, retry with a renewed deadline, or adaptive optimizer choice is accepted.

AdamW updates all parameters, with betas `(0.9,0.95)`, epsilon `1e-8`, weight decay `0.1`, and `fused=False, foreach=False`. Before one-based update `j`, the learning rate is `3e-5*j/20` for `j <= 20`; otherwise it is `3e-6 + 0.5*(3e-5-3e-6)*(1+cos(pi*(j-20)/380))`. Global L2 gradient clipping is 1.0 with nonfinite errors enabled and `foreach=False`.

Parameters remain FP32. Training forwards use CUDA BF16 autocast; cross entropy is FP32. Each microbatch uses summed cross entropy divided by 16,384, accumulated across eight microbatches. TF32 is disabled. Deterministic algorithms are enabled, cuDNN benchmarking is disabled, and CUBLAS workspace configuration is `:4096:8`. Torch uses eight intra-op threads and one inter-op thread. The model must run on a CUDA device supporting BF16; absence of a qualified device is an infrastructure failure, not a candidate score.

The scientific package versions are torch `2.7.1+cu128`, transformers `4.46.3`, NumPy `2.2.6`, safetensors `0.4.5`, and tokenizers `0.20.3`. The image uses Python 3.10; trusted training does not enforce the original recipe's Python 3.12 patch version. The numerical recipe is adapted from the supplied W2-PT06A frozen source recipe and modules.

## Trusted training interface

`/workspace/training.py` exports:

```
run_training(*, model_root, train_root, submission_path, seed, deadline_unix)
    -> (model, receipt)
```

All arguments except the contents of the submission file are trusted controller inputs. Training never imports from the submission and never receives or loads evaluation data. The controller must copy this training module unchanged into its isolated verifier image, alongside the unchanged frozen `data.py`, `evaluate.py`, and `policy.py` modules.

`deadline_unix` is the original absolute controller deadline. Training checks both wall-clock and monotonic remaining time, including audit and model loading. The controller independently enforces that same deadline across training, evaluation, synchronization, and cleanup; it must not issue a fresh evaluation deadline. Expiry or infrastructure errors propagate; there is no fabricated zero or partial-run score.

The receipt includes `updates`, `actual_tokens`, `charged_compute`, `elapsed_seconds`, `submission_sha256`, and the training manifest checksum. `actual_tokens` counts prediction targets, including EOS. `charged_compute` records the fixed charge in `training_target_tokens`; it is a work counter, not measured FLOPs or accelerator time. `elapsed_seconds` is measured callable wall duration through final training synchronization, not an estimate or a whole-request timer. Receipts are trusted provenance only and are not candidate-reported scores.

## Development and final evaluation

Generate the baseline with `python /workspace/starter.py`. Run `python /workspace/develop.py --submission /submission/plan.json --output /workspace/dev.json` for development. The development bridge is independently supplied, invokes fresh trusted training, and defaults to seed 1729. Final seeds come only from the trusted grader/controller; no submitted seed field exists. Public development consumes the agent's existing allocation rather than creating an extra budget.

The independent verifier calls `frozen.evaluate.evaluate_model` on the returned model and the applicable evaluation dataset. It uses the supplied within-document 256-token windows, FP32 forwards and cross entropy, FP64 token-sum accumulation, and the arithmetic macro mean of technical and general token-average NLL. The frozen evaluator returns `aggregate_nll` and `exp_negative_aggregate_nll`. The result artifact exposes `native_nll`; lower is better. Reward is `exp(-native_nll)` without scalar clipping. Only the trusted grader writes `reward.json`. A meaningful poor candidate receives its measured poor score.

The unchanged old frozen policy validator describes a different staged-policy format and is not this submission interface. This task uses its own strict two-field validation in trusted training while reusing the frozen parsing and normalization utilities unchanged.

## Runtime envelope

The intended host envelope is one GPU, eight CPUs, 32 GB RAM, and 16 GB storage. Harbor is version 0.23.0 with a single agent step: agent allocation 6000 seconds, verifier allocation 1200 seconds, total 7200 seconds. Host integration owns GPU assignment, isolation, network denial in the verifier, credentials, dispatch, and resource enforcement. The agent does not run Docker. Training quality, timing, and difficulty are unmeasured; the reference is not promised to outperform uniform weights.
