# Frozen-predictor calibration

## Data

`/data/calibration.npz` has 40,000 rows, `dev.npz` has 12,000 rows, and `target.npz` has 24,000 rows. These source rows and the 100,000 teacher-training rows are disjoint. Calibration is stratified; development and target have different covariate mixtures. All three public caches may be used. There is no predictor-query interface.

Each NPZ contains `l` (N,7 float64), `cov` (N,7 float64), and `sample_id` (N fixed-width ASCII digest). Labeled caches additionally contain `y` (N int64, classes 0 through 6, corresponding to raw cover types 1 through 7). `sample_id` is opaque and is not a source-row number. `/data/manifest.json` records cache counts and SHA-256 identities. `/data/feature_schema.json` records covariate order and the teacher-training normalization constants.

The teacher is scikit-learn HistGradientBoostingClassifier with learning_rate=0.1, max_iter=100, max_leaf_nodes=31, max_depth=None, min_samples_leaf=30, l2_regularization=1.0, max_bins=64, early_stopping=False, random_state=1729, trained once on 100,000 stratified UCI Covertype rows. The teacher is frozen and is not distributed. Its probabilities are clipped to [exp(-20),1], normalized per row, then logged to form `l`.

`cov` consists of raw columns 10,11,12,13 (four wilderness indicators), then raw columns 0,2,3 (elevation, slope, horizontal distance to hydrology). Only the last three are standardized, using teacher-training population means and standard deviations. Raw column indices are zero-based. `x = concatenate([l,cov], axis=1)` has 14 columns.

## Submission

Submit exactly `/submission/calibrator.npz`. It must be a ZIP/NPZ containing exactly these six arrays, with no extra members:

| Name | Shape | dtype |
|---|---|---|
| A | (7,7) | float32 |
| G | (7,7) | float32 |
| b | (7,) | float32 |
| U | (14,32) | float32 |
| c | (32,) | float32 |
| V | (32,7) | float32 |

Every entry must be finite with absolute value at most 50. The archive must be at most 131072 bytes, and the sum of declared uncompressed ZIP member sizes must be at most 65536 bytes. Members are exactly `A.npy`, `G.npy`, `b.npy`, `U.npy`, `c.npy`, and `V.npy`, without duplicates. No pickle or object arrays are allowed. `numpy.savez` is suitable. Only data is loaded; candidate Python code is never imported.

## Inference and scoring

Inference converts inputs and parameters to float64 and computes

`z = l @ A + cov @ G + b + tanh(x @ U + c) @ V`.

Probabilities use float64 stable logsumexp normalization. The primary metric is mean negative log likelihood across all target rows; lower is better. Scalar reward is `exp(-NLL)`. Reports also include multiclass Brier score (sum of squared errors across classes, then mean across rows), argmax accuracy, and selective classification error on the `floor(0.8*N)` rows with largest maximum predicted probability. Confidence ties are broken by ascending public `sample_id`; class ties use the smallest class index. Auxiliary metrics do not affect reward or validity. Poor but finite predictions remain valid.

Artifact SHA-256, byte size, validity, and metrics are separate report fields. Invalid artifacts receive no development metrics. Public development and private final scoring have the same numerical semantics. The final scorer is maintained separately, not supplied by the candidate.

## Local tools and limits

`python /opt/starter/initialize.py` fits a bounded scalar temperature on calibration labels and writes `/submission/calibrator.npz`. `python /opt/calibration/develop.py /submission/calibrator.npz --data /data/dev.npz` is the authoritative development evaluator. Both accept explicit paths; use `--help`.

Harbor 0.23.0 runs one step with 4 CPUs, 16384 MB, a 6000-second agent timeout, and no task network. Final verification has a 1200-second timeout. NumPy 2.2.6, SciPy 1.15.3, scikit-learn 1.7.2, and threadpoolctl 3.6.0 are provided by the pinned base environment. No training or asset generation occurs at import time.
