# Click-log ranking contract

## Objective and permitted information

Learn a ranker using real MSLR-WEB10K document features and known-propensity simulated clicks. This is explicitly semi-synthetic exposure: the clicks are not observed Bing traffic, and this task does not establish causal ground truth. Optimize mean full-catalog query NDCG@10. NDCG@20 is diagnostic.

The public training split contains all 6,000 queries and 723,412 documents. Public development contains 2,000 queries and 235,259 documents with original relevance labels. You may use public development labels for training or tuning. The separate final split contains 2,000 queries and 241,521 documents. Original training relevance and final relevance are not available to you. There is no external network access.

## Public training data

`/workspace/data/train.npz` contains these arrays, with N = 723412:

| Key | dtype | Shape | Meaning |
| --- | --- | --- | --- |
| features | float32 | [N,136] | Document features |
| offsets | int64 | [6001] | Query boundaries, beginning at 0 and ending at N |
| query_ids | int64 | [6000] | Query identifiers, not model inputs |
| position | int32 | [N] | Logged positions, starting at 1 within each query |
| propensity | float64 | [N] | Examination probabilities |
| clicks | int16 | [N] | Click counts from 0 through 8 |
| impressions | int16 | [N] | Always 8 |

Documents belonging to query q occupy `[offsets[q], offsets[q+1])`. Original document order within these slices is the scoring tie-break order. All 136 features are min-max normalized separately within each query to [0,1]; a constant feature column becomes zero. Normalization uses query features only, not labels, and requires no fitted statistics. Do not normalize again with training-wide fitted statistics unless your exported model can express the resulting scoring function on the supplied inputs.

## Logging mechanism

The logging order uses the original, pre-normalization feature at zero-based index 104, with an independent Gumbel perturbation for each document scaled by that feature's within-query standard deviation. Positions are ranks 1 through the query size in that noisy ordering. The supplied `position` array is the realized order; the supplied arrays, rather than regeneration of the random logs, define the training observations.

For position r, examination probability is `p = max(0.03, r**(-0.8))`. If the original relevance is y, each of eight independent impressions produces a Bernoulli click with probability `p * (2**y - 1) / 15`. Thus `clicks` is the count of eight independent draws for the document. Each document has eight impressions, including unclicked documents. The supplied propensity is examination probability, not relevance and not click probability. Original relevance takes integer values 0 through 4 and is not included in training data.

## Submission format

Write only the execution model to `/submission/model.json`. Its size must be at most 16 MiB (16,777,216 bytes). It must be a data-only JSON object, with no duplicate keys anywhere, no nonfinite numbers, and exactly these keys:

- `schema_version`: integer 1.
- `base_score`: finite number.
- `linear`: array of exactly 136 finite numbers.
- `trees`: array containing between 0 and 512 trees.

Each tree is an object with exactly five keys: `left`, `right`, `feature`, `threshold`, and `value`. Each is an array of the same length N, with 1 <= N <= 511. Node 0 is the root. Child indices and feature indices must be integers, not booleans.

A leaf has `left = right = -1` and `feature = -1`. An internal node has two in-bounds child indices and a feature index from 0 through 135. Every node must be reachable from the root exactly once: no cycles, shared children, or unreachable nodes. Root depth is zero; maximum depth is eight edges. Every threshold and value must be finite, including unused entries. Leaf thresholds are unused; internal values are unused.

For each document, scoring uses float64 arithmetic:

`base_score + X @ linear + sum(tree_leaf_value for each tree)`

At an internal node, traverse left if `feature_value <= threshold`, otherwise right. Each tree contributes its reached leaf's value. There is no separate learning-rate field: leaf values must already include shrinkage. Scores must be finite. Query IDs, logging position, clicks, impressions, and propensity are not inference inputs. Candidate code, pickle files, external models, caches, and additional inference artifacts are not used. A linear-only model with an empty `trees` array is valid.

## Evaluation

Run:

`python3 /workspace/develop.py --submission /submission/model.json --output /workspace/dev.json`

The optional `--data PATH` argument defaults to `/workspace/data/dev.npz`. This entrypoint evaluates against public development data, not final labels. Its evaluator and the real NPZ assets are supplied by the task caller.

Evaluation ranks every document in each query, with decreasing score. Equal scores retain original document order. For cutoff k, DCG uses gain `2**relevance - 1` and rank discount `log2(rank + 1)` with rank starting at 1. IDCG is the ideal top-k ranking over all labels in that query. A query with zero IDCG contributes zero. The arithmetic mean over all queries is reported. Ranking scores are not clipped.

The machine result includes `task_id`, `validity`, `failure_category`, `native_metrics` containing `ndcg_at_10` and `ndcg_at_20`, `reward`, `artifact_identity.sha256`, `execution.wall_seconds`, `evaluated_queries`, and per-query `sufficient_statistics`. Valid reward is mean NDCG@10. Invalid submissions have validity false and reward zero. Missing or failed trusted data/infrastructure is not a candidate failure: it exits with status 3, has null validity/reward if represented diagnostically, and must not produce a reward JSON or numeric reward file. The separately authored verifier recomputes final metrics from trusted original relevance.

## Starter and resources

Run `python3 /workspace/starter.py` to train and export a genuine naive-click-rate baseline on the entire training split. Optional flags are `--train PATH` and `--output PATH`. It uses scikit-learn 1.7.2 `HistGradientBoostingRegressor`, with max_iter=32, max_leaf_nodes=15, learning_rate=0.1, max_depth=6, and random_state=1729. Early stopping is disabled so no training documents are held out. Its target is clicks/impressions. The starter does not claim to correct exposure bias or guarantee any particular score.

The environment uses Python 3.11, NumPy 2.2.6, SciPy 1.15.3, scikit-learn 1.7.2, joblib 1.5.2, and threadpoolctl 3.6.0. Limits are 8 CPUs, 32768 MiB RAM, and no GPU. Agent time is 6000 seconds and verifier time is 1200 seconds. Runtime and task difficulty have not been measured. No training occurs merely by importing the starter.

## Source and usage terms

The original source is MSLR-WEB10K. Microsoft original online usage terms apply; the public mirror declares no license. No open-license claim is made here. The caller retains the original source page and usage agreement.

The pinned mirror is `philipphager/MSLR-WEB10k` at revision `e8b9021084b6824f950175d3d23df7ffbfb14bac`. Supplied source identities are:

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| train.parquet | 260417281 | 294bf60bf0fb72e7f3b41c396e3e5589438cbd15cf444ec6c0938b3ce0f37e20 |
| validation.parquet | 85041520 | 95af427a4f8f5d0974c2647de986e7903ee1caea269557c7472c016308c38d9a |
| test.parquet | 86072112 | b809399f3299e1070a782caac0541db3c51c9dfc436c44c62ec5543e7a57e804 |

These are source-Parquet identities, not claims that these files were downloaded during this implementation and not checksums for the derived public NPZ files. No data downloads are needed during solving.
