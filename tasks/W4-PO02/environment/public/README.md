# W4-PO02: Reasoning curriculum and exposure scheduling

Submit only `/submission/schedule.json`, a JSON object with exactly one key,
`order`. Its value must be a list of 2048 string IDs from `train.jsonl`.
Each of the 1024 source IDs must occur exactly twice. Arbitrary interleaving
and repeated adjacent exposures are legal. No recipe fields or code are
accepted. The supplied starter is a deterministic random permutation of
the multiset containing each ID twice.

Public data: `/task/public/train.jsonl` contains id, question, answer, and
difficulty; `/task/public/dev.jsonl` contains id, question, and answer.
Difficulty is the count of original <<arithmetic=answer>> annotations.
All original question and answer strings, including explanations and ####
gold, are retained. Source IDs are SHA256(UTF8(question.strip())). Original
train rows are sorted by these IDs: first 1024 train, next 64 dev.
Final comprises 128 independently sorted official-test rows and is private.
The annotation-count difficulty is not an empirical model difficulty.

Run development evaluation with the caller-provided trusted evaluator:

    python /task/public/evaluate.py --submission /submission --suite dev --output /tmp/dev.json

Each evaluation trains a fresh locked Qwen2.5-Math-1.5B base. Custom LoRA
rank 8, alpha 16 targets q_proj/v_proj in all 28 layers. Dev seed is 1729;
final seed is 2718. A uses Gaussian std 0.02 and B starts at zero. Frozen
base operations use BF16, trainable A/B and optimizer states float32.
AdamW: lr 2e-4, betas (0.9,0.999), eps 1e-8, weight_decay 0; clip norm 1;
constant learning rate, no warmup. There are exactly 128 updates of 16
contiguous schedule entries, split into physical batches of 4. The loss is
the sum of completion token losses divided by the entire effective group's
target-token count, not a mean of per-row losses. Gradient checkpointing
is enabled. The final model is always the result of all 128 updates.

The exact prompt is `Question: {question}\nAnswer:`. Training concatenates
the original answer directly after it. The fast tokenizer's offsets mask
tokens wholly within the prompt; boundary-straddling tokens are completion
tokens. The first 511 concatenated-text tokens are retained, then one EOS
is appended and supervised. Padding is masked. No chat template or extra
BOS is inserted. Generation uses the same prompt, left padding without
prompt truncation, greedy decoding, batch 8, and at most 256 new tokens.

The trusted scorer accepts a numeric value after the last ####, Final:,
or last boxed number, otherwise the last numeric expression. It safely
parses numerical values using Fraction after removing thousands commas,
and compares to the source #### gold with absolute tolerance 1e-6.
Malformed model answers count incorrect. Accuracy is the mean across all
64 dev or all 128 final rows; parse rate is reported separately. Valid
poor schedules receive their actual accuracy, not an artifact error.
The caller-owned evaluator defines precise extractor edge cases and reports
accuracy, parse rate, exposure/update counts, actual timings, artifact hash,
validity/failure category, and execution scope. Runtime or missing-asset
failures are infrastructure failures with null score.

The trusted engine exposes train_curriculum(model_dir,train_path,order,seed,
output_dir=None) and generate_answers(model,tokenizer,prompts,batch_size=8,
max_new_tokens=256). It never reads final data during training. The model
is local at `/task/model`; network access and remote code are disabled.
The submission is schedule data only, never imported Python code.

Runtime: Harbor 0.23.0 single step, one H100 or RTX PRO 6000 GPU, 8 CPUs, 64GiB RAM;
agent budget 6000 seconds and separate verifier budget 1200 seconds.
Dependencies: Python 3.11, torch 2.7.1+cu128, transformers 4.46.3,
tokenizers 0.20.3, safetensors 0.4.5, numpy 1.26.4. No peft is needed.

## Provenance and notices
GSM8K: https://github.com/openai/grade-school-math at revision
3101c7d5072418e28b9008a6636bde82a006892c, MIT license. The exact original
license is retained in LICENSE.gsm8k. Data was acquired without model
inference. public_manifest.json inventories actual generated public bytes.
The shared model host retains the original Apache-2.0 model LICENSE and
README in `/task/model`. model.lock.json records the supplied content lock;
it is not a claim that model bytes have already been materialized.
No quality, difficulty, training-time, or resource-availability measurement
is asserted by this asset build.
