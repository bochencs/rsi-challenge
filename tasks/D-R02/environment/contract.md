# MovieLens chronological recommendation

## Public inputs

The supplied data are real MovieLens 1M observations, not synthetic examples or a reduced fixture. Paths are relative to `/workspace/data`:

- `metadata.json`: JSON metadata including `n_users`, `n_items`, `train_rows`, `cutoff_train`, `cutoff_dev`, `catalog_original_ids`, `max_history`, `score_metric`, and `source_rows`.
- `train.npy`: an int64 array of shape `[700144, 4]`. Columns are zero-based user index, zero-based catalog item index, integer rating from 1 through 5, and timestamp.
- `dev.jsonl`: the supplied public chronological development queries. There are 1,317 queries with 2,076 relevant items in total. The development evaluator consumes this file directly.

There are 6,040 users and 3,633 catalog items. Only items observed in training belong to the catalog. `catalog_original_ids[i]` maps catalog index `i` to the original MovieLens item ID; model arrays use catalog indices, not original IDs. The training cutoff is 974862386 and the development cutoff is 976422054. The original source contains 1,000,209 rows.

Each supplied query represents one user's first unseen positive timestamp group in its evaluation window. Relevant items tied at that timestamp form a set. Every history event is strictly earlier than the query timestamp. The provided history is chronological, oldest first, and contains at most the last 50 events. The exclusion set contains all previously observed items, including observations older than the retained history. Do not infer the exclusion set from the last 50 events alone.

The supplied query files and evaluator define their JSON field names and positive-label construction. This document does not introduce replacement field names or reconstruct those files. The development CLI is the stable interface for evaluating the supplied queries.

Public training data, metadata, and development data are legal for training and model selection. Private final queries and labels are not training inputs and are not present in the agent environment.

## Submission

Write a data-only NumPy ZIP archive at `/submission/model.npz`. It must contain exactly these six arrays, each finite float32:

| Array | Shape |
| --- | --- |
| `user_factors` | `[6040, d]` |
| `item_factors` | `[n_items, d]` |
| `history_factors` | `[n_items, d]` |
| `item_bias` | `[n_items]` |
| `position_weights` | `[50]` |
| `rating_weights` | `[5]` |

The common latent dimension `d` is an integer from 16 through 256 inclusive. Obtain `n_items` from metadata. Both the archive size and the total decompressed member size, including NPY headers, must be at most 32 MiB (33,554,432 bytes).

The archive must have exactly one uniquely named NPY member per array. Object arrays, pickle payloads, extra arrays, executable inference code, and query-ID lookup tables are prohibited. Arrays are loaded with `allow_pickle=False`. Export all required parameters in this single file; inference cannot depend on training caches or other artifacts. Training may start from any legally available public information; no pretrained checkpoint is supplied or required.

Position and rating weights may be negative. There are no additional training-recipe restrictions.

## Exact inference semantics

All scoring arithmetic uses float64 values converted from the submitted float32 arrays. For a query with user `u` and `m` history events, event `j` has item `i_j` and rating `r_j`, where `j` runs from 0 through `m-1`:

```
a_j = position_weights[50 - m + j] * rating_weights[r_j - 1]
h = sum_j(a_j * history_factors[i_j]) / max(1, sum_j(abs(a_j)))
q = user_factors[u] + h
scores = item_factors @ q + item_bias
```

For an empty history, `h` is the zero vector. All previously seen items are excluded by assigning score negative infinity. Rank the full catalog by descending score, breaking exact ties by ascending catalog item index. Evaluation does not sample negative candidates.

For binary relevant set `R`, DCG@20 is the sum of `1/log2(rank+1)` over relevant recommended items at one-based ranks up to 20. IDCG@20 is the same discount sum over ranks 1 through `min(20, len(R))`. NDCG@20 is DCG divided by IDCG. Recall@20 is the number of relevant items retrieved divided by `len(R)`. Metrics are equal-weight means over all queries. The native reward is mean NDCG@20 without thresholds; Recall@20 is diagnostic.

## Development commands

Create the honest smoothed positive-item-popularity starter:

```
python3 /workspace/starter.py --data-root /workspace/data --output /submission/model.npz
```

Evaluate a submission using the independently supplied evaluator:

```
python3 /workspace/develop.py --submission /submission/model.npz --output /submission/dev-result.json
```

The evaluator also accepts `--data-root`, defaulting to its sibling `data` directory, and `--seconds`, defaulting to 1100. It evaluates the full public development set. It snapshots the model before validation and scoring and does not execute submitted Python.

Results contain `task_id`, `validity`, `failure_category`, `native_metrics` with `ndcg_at_20` and `recall_at_20`, `reward`, `artifact_identity.sha256`, `execution.wall_seconds`, `execution.evaluated_queries`, and per-query sufficient statistics. Invalid submissions have `validity=false` and reward zero. Trusted-asset or infrastructure failures have `validity=null`, reward null, and exit code 3; they are not evidence of poor model quality. A valid zero score remains a valid result.

## Runtime

The intended runtime is CPU-only with 8 CPUs and 32 GiB RAM. The host controls resource allocation, job dispatch, and the single-step episode budget: 6000 seconds for the agent and 1200 seconds for verification. Do not require runtime package downloads or Docker inside the agent.

Scientific package versions are NumPy 2.2.6, SciPy 1.15.3, and scikit-learn 1.7.2. The final verifier is independently authored and runs separately; development results do not substitute for final grading.

Queries are JSONL objects with exactly user (zero-based integer), timestamp (Unix seconds), history (oldest-first [item, rating, timestamp] triples, at most 50), excluded (all previously observed item indices), and relevant (unseen positive item indices at the first eligible future timestamp). Positive means rating at least 4. Histories contain strictly earlier timestamps; tied history timestamps are ordered by item index. Tied positive events are evaluated together. All recommendation indices use the training catalog map in metadata.json.

A query is eligible only after the user has at least one strictly earlier observation of a training-catalog movie. The first unseen positive timestamp group is selected subject to this condition within its evaluation window; users without an eligible group do not create queries. This documents the existing frozen construction and does not change any assets.
