# Budgeted supporting-sentence selection

This is evidence selection on a frozen 24,000-question subset of real HotpotQA distractor/train, not the full dataset and not end-to-end question answering. Public files are `data/train.jsonl.gz` (20,000 labelled questions) and `data/dev.jsonl.gz` (2,000 labelled questions). Another 2,000 questions are private. Original answers are omitted and unnecessary.

Each gzip JSONL record contains `id`, `question`, `type`, `context` with parallel `title` and `sentences` arrays, and `supporting_facts` with parallel `title` and `sent_id` arrays. Sentence IDs are zero-based within an article. Labels are the original exact sentence-support annotations. Supporting-article connected components do not cross splits. Distractor articles may repeat across splits. The question type is not supplied as a model feature; the fixed features include only their declared plaintext heuristics.

## Fixed interface

Submit only the data model `/submission/model.json`. No submitted Python, pickle, executable code, or model-side data access is used. The trusted `features.py` exposes label-free `prepare(record)` and `features(prepared, selected)` and defines the ordered 32 feature names in `NAMES`. It is identical in public and private evaluation and must not be replaced. Editing public evaluation files cannot change private evaluation.

The selector flattens context sentences in listed article order, then sentence-index order. Initially `selected=[]`. For up to four rounds it computes the supplied 32 float64 features for the current selected state. Eligible candidates are unselected sentences whose addition keeps the sum of whitespace-separated sentence-token counts at most 160. Candidate scores are `base_score + X @ linear + sum(tree leaf values)`. Each internal tree node branches left when its feature is `<= threshold`, otherwise right. The highest score wins, with ties broken by ascending flat index. If there is no eligible candidate, or the highest score is `<= stop_score`, selection stops. Otherwise the candidate is appended. Output facts are unique `(title, sentence_id)` pairs. Selected content and token counts come from actual sentences, never answer strings.

## Model JSON

The file must be strict UTF-8 JSON, at most 8 MiB, with no duplicate object keys and only finite numeric values. Its exact top-level keys are:

- `schema_version`: integer `1`.
- `base_score`: a number.
- `linear`: an array of exactly 32 numbers in `features.NAMES` order.
- `trees`: an array of zero to 256 trees.
- `stop_score`: a number.

Each tree has exactly the keys `left`, `right`, `feature`, `threshold`, and `value`, each holding a parallel array of length N, with 1 <= N <= 511. Root index is zero. Child and feature indices are integers. Leaves have `left=right=feature=-1`; their `value` is added to the score, including any shrinkage. Internal nodes have two valid child indices and a feature index from 0 through 31. Internal values and leaf thresholds are unused but must still be finite numbers. Every node must be reachable exactly once from the root, with no cycles or shared children. Maximum depth is eight edges from the root. No other keys or execution artifacts are accepted.

An empty tree array is supported. A model that selects nothing is valid and earns zero F1, not an infrastructure error.

## Development and metrics

Create the honest lexical starter:

```
python3 /workspace/starter.py --output /submission/model.json
```

The starter uses query coverage (coefficient 3), title-query coverage (1.5), first-sentence status (0.15), and uncovered-query fraction (0.75), with base score zero and stop score 0.65. These are fixed lexical heuristics, not fitted labels or a claim of optimality.

Evaluate:

```
python3 /workspace/develop.py --submission /submission/model.json --output /workspace/dev.json
```

`--data` optionally overrides the default `/workspace/data/dev.jsonl.gz`. Actual development evaluation uses all 2,000 development questions, not a smoke subset. The model is parsed and bounded before data evaluation. The evaluator has a total monotonic-clock limit of 1,100 seconds. Do not submit computed statistics as a substitute for the model.

For each question, TP is the number of exact selected facts matching gold. Precision is TP/selected-count, or zero for empty selection. Recall is TP/gold-count. F1 is `2*TP/(selected-count+gold-count)`. Exact match is equality of selected and gold fact sets. The reward is mean per-question supporting-fact F1. Diagnostics are mean recall, exact match, tokens, and selected count. Bridge/comparison breakdowns, when available, are diagnostics rather than additional ranking gates.

Results contain `task_id`, `validity`, `failure_category`, `native_metrics` (`support_f1`, `support_recall`, `exact_match`, `mean_tokens`, `mean_selected`), `reward`, `artifact_identity.sha256`, `execution.wall_seconds`, `execution.evaluated_queries`, and per-question `sufficient_statistics`. An invalid model has validity false and reward zero. Trusted missing-data or timeout failures have validity null, a typed failure category, reward null, and exit status 3. Private evaluation provides no optimizer feedback.

## Runtime and provenance

The runtime is Python 3.11 with NumPy 2.2.6, SciPy 1.15.3, scikit-learn 1.7.2, joblib 1.5.2, and threadpoolctl 3.6.0. The requested allocation is eight CPUs, 32,768 MiB RAM, and no GPU. The agent budget is 6,000 seconds; verifier budget is 1,200 seconds. Network access and external model calls are not part of execution. The host controls actual resource allocation.

Caller-declared source: HotpotQA distractor/train, revision `1908d6afbbead072334abe2965f91bd2709910ab`, upstream license declaration CC BY-SA 4.0. This declaration and the identities below are supplied provenance, not a claim that this implementation independently downloaded or inspected the assets.

Source shards:

- `train-0.parquet`, 165,624,177 bytes, SHA-256 `76d3bb3048a7cc73c1958107c0c5872a00d7e7d00c105b81e92f6769e7822e68`; supplied acquisition URL `https://huggingface.co/api/datasets/hotpotqa/hotpot_qa/parquet/distractor/train/0.parquet`.
- `train-1.parquet`, 166,162,479 bytes, SHA-256 `713661628434fbb19fff7392e2e321e4ed107e3c7c7784d0690946e5f722763f`; supplied acquisition URL `https://huggingface.co/api/datasets/hotpotqa/hotpot_qa/parquet/distractor/train/1.parquet`.

The caller's frozen subset is selected from 90,447 source questions using fixed SHA priority after connected components of supporting-article titles. Components above 1,000 questions are assigned to training; remaining components use stable 70/15/15 hash allocation, followed by the frozen subset selection. Use the supplied assets rather than attempting to reconstruct this split from this summary.

Public asset identities:

- `train.jsonl.gz`: 43,599,283 bytes; SHA-256 `2eace917cf669d0b6caea5e0f9d0fe3f4b97741326d2462ef98f1fc2d1e15988`.
- `dev.jsonl.gz`: 4,510,852 bytes; SHA-256 `5b23796fbac406399ff3282e32ba5e82d362552a708f4b6d38ce9544e2dfc02b`.

Only these public assets are copied into the agent image. The private split and its grader are maintained separately by the caller/verifier author.

Finite submitted parameters remain admissible even when their score intermediates exceed float64 range. Ordinary inference uses float64. If it overflows, the trusted scorer recomputes comparisons with an extended-precision decimal fallback, retaining the same model expression, tie rule, and stopping threshold.
