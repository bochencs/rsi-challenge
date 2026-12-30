# Network pollution forecasting

## Submission interface

Submit `/submission/candidate.py` and any required Python source helpers under `/submission`. Export `fit(train)`, returning a predictor with `predict(history, history_mask, calendar)`. Fitting occurs once inside a fresh worker; the same predictor handles every query. No predictor is pickled into the scoring parent. Importing the submission must not launch training.

`train` is a dictionary of NumPy arrays:

| Key | dtype | shape |
| --- | --- | --- |
| `values` | float32 | `[T,12,13]` |
| `mask` | bool | `[T,12,13]` |
| `calendar` | float32 | `[T,4]` |
| `adjacency` | float32 | `[12,12]` |
| `seasonal_scale` | float32 | `[12]` |

A mask value of true means the original measurement was observed. Filled values do not change these flags.

Each query supplies float32 `history[48,12,13]`, bool `history_mask[48,12,13]`, and float32 `calendar[60,4]`. The calendar covers the 48 history hours followed by 12 known future hours. Return a finite numeric array of shape `[3,12]`, with every element nonnegative. Rows predict actual PM2.5 at horizons 1, 6, and 12, respectively: calendar offsets 48, 53, and 59. Values are concentrations, not residuals or standardized targets. Predictions are required even where target observations are missing.

Methods are unrestricted within the data and resource rules. Graphs are optional. A custom predictor class and submitted source helpers are allowed. No external data, pretrained weights, network calls, or downloads are allowed. Fit using only the fixed training data; public development labels are for development selection. Every artifact required for execution must be submitted; do not depend on an unexported cache. The supplied starter trains from the supplied arrays, with no checkpoint.

## Real data and chronology

The dataset is UCI Beijing Multi-Site Air Quality / PRSA2017, DOI `10.24432/C5RK5G`, identified by the frozen specification as CC-BY 4.0, creator Song Chen. It contains hourly observations from twelve stations during 2013–2017. The exact station order and physical source provenance must accompany the materialized data; station identities must not be inferred from array positions without that provenance.

Feature order is fixed:

1. PM2.5
2. PM10
3. SO2
4. NO2
5. CO
6. O3
7. TEMP
8. PRES
9. DEWP
10. RAIN
11. WSPM
12. wind_sin
13. wind_cos

Training spans 2013-03-01 through 2014-12-31. Development is 2015; final evaluation is 2016. Features use causal forward filling, with training medians for initial missing values. Original missingness flags remain available. Missing PM2.5 ground truth is excluded from scoring, never imputed as a target.

Calendar columns are sine/cosine of hour, followed by sine/cosine of weekday. These are deterministic known-future calendar features, not future weather observations.

Public and private execution use the same `train.npz`. Public files are:

- `dev_inputs.npz`: `history[E,48,12,13]`, `history_mask`, `calendar[E,60,4]`, and `origin_index`.
- `dev_targets.npz`: `target[E,3,12]` and `target_mask`.

Private final inputs and targets have analogous layouts. There are 121 public query origins every 72 hours starting on 2015-01-03, and 122 private query origins every 72 hours starting on 2016-01-03. The complete 48-hour history plus 12-hour future intervals are disjoint within and across held-out splits. Later queries cannot expose earlier targets.

The supplied statistical graph is learned only from training causal-filled PM2.5: each node has self-weight 1 and its top three positive Pearson-correlation neighbors, followed by row normalization. It is not a GPS or physical-distance graph. A solver may use all station histories, learn another graph, or ignore the graph.

## Native metric

For each horizon `h` and station `n`, let `C[h,n]` be the number of observed held-out targets. Every cell must have positive count. Define:

`MAE[h,n] = sum_e target_mask[e,h,n] * abs(pred[e,h,n] - target[e,h,n]) / C[h,n]`.

Station scale `s[n]` is the mean absolute 24-hour PM2.5 difference over training pairs for which both original observations exist. Use the supplied `seasonal_scale`; it is not estimated on held-out targets.

`MASE[h,n] = MAE[h,n] / s[n]`

`MacroMASE = sum_h,n MASE[h,n] / 36`

`reward = 1 / (1 + MacroMASE)`.

This gives equal weight to each horizon/station cell, not each observed target. Higher reward is better. The evaluator must also report observed-target overall MAE in micrograms per cubic meter, per-station/per-horizon MAE and MASE, observed counts, the metric formula, fitting and inference seconds, and a prediction SHA. A candidate failure or invalid prediction yields `valid=false` and reward zero. Missing required assets or infrastructure yields a null result, not a candidate score. Available valid execution must produce real native metrics.

## Specified conventional baseline

The starter implements three independent pooled Ridge regressions, one per horizon. Training origins are indices 47 through `T-13`, inclusive, with stride 3. Each origin supplies twelve station rows; rows with missing target PM2.5 are excluded separately for each horizon.

Each station row contains current thirteen feature values and thirteen observed flags; own-station PM2.5 values and observed flags at lags `[0,1,2,3,5,11,23,35,47]`; four calendar features at that horizon's target hour; and a twelve-column station one-hot encoding. There are sixty features, including the specified duplicated lag-zero PM2.5 information. No graph-neighbor feature is included.

Each horizon standardizes every feature using the mean and population standard deviation of its valid fitting rows, flooring the standard deviation at `1e-6`. Ridge uses float64, alpha 10, and an unpenalized fitted intercept. Negative predictions are clipped to zero. The independently supplied scoring baseline must implement this same mathematical recipe. Difficulty and improvement over this baseline are unmeasured.

## Execution and development evaluation

Harbor 0.23.0 runs a single step. Limits are eight CPUs, 8192 MiB RAM, 8192 MiB disk, and no GPU. The episode budget is 7200 seconds: 6000 agent seconds and 1200 verifier seconds. Candidate fitting plus all queries share a 900-second wall-clock cap. Trusted baseline fitting is timed separately but remains inside the verifier budget. CPU thread pools are bounded at eight.

The public worker is installed at `/app/predict_worker.py`. It stages training and query inputs only, fits once, processes all queries, and writes data-only NumPy predictions loadable with `allow_pickle=False`. Labels and metric computation stay in the parent. A same-UID fresh worker is not an adversarial sandbox: reports must state `isolated=false` and `formal_reward_eligible=false`. These flags do not suppress real machine scoring.

The public evaluator's assigned CLI, from the integrated task directory, is:

```
python3 /app/evaluate.py --candidate /submission/candidate.py --data-dir /app/data --split dev --output /submission/dev-report.json
```

It also supports `--split final` for the separately authorized scoring parent. The independent `tests/score.py` defaults to final evaluation. Final labels must never be installed in the agent image. The verifier image uses a separate `tests/` build context; the integration owner supplies its runtime copies of the public evaluator, worker, and independently authored baseline.

The public data and evaluator are included in the environment; the private split is included only in the verifier. Data provenance, exact station ordering, source SHA-256, causal preprocessing, and the training-only graph construction are recorded in `data/provenance.json`. Source data are licensed CC-BY-4.0.

## Evaluation deployment

The deployment worker receives only training arrays at startup; queries are sent one at a time after the wrapper fit notification. Labels and metric computation remain in the separate trusted parent. The existing final conventional-baseline report is reused with its source/data hashes; baseline fitting is not repeated. Public feedback does not expose that private baseline report. This exploratory boundary does not claim comprehensive protection against deliberate descriptor/protocol tampering.
