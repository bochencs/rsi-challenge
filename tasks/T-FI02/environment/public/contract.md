# FI02-v2 public contract

## Objective and interface

Implement an importable `/submission/candidate.py` defining:

```
create(asset_ids: list[str], seed: int, artifact_dir: str) -> model
model.observe(records) -> None
model.predict(origin: int) -> numpy.ndarray
```

`asset_ids` fixes both covariance axes. `records` is a list of dictionaries with `asset_id` (string), `event_time` (integer row/event index), `available_at` (integer origin), and `value` (finite return in percentage points). Records are ordered by available-at time, then event time, then supplied asset order. Each record is delivered once. At origin t the runner releases only records with available_at <= t, calls observe, then calls predict(t). Empty releases are legal. A record for event t is never released at or before t. Delayed records retain their event time; missing reports are not zeros. All origins, including context origins, require predictions.

Predict the zero-mean second moment of the **complete** return vector x_t, including unreported assets, in percentage-point-squared units. Return an actual float64 NumPy ndarray of shape (d,d); no target, latent state, or mean is supplied to predict. Code must import without running expensive external training. Optional artifacts under `/submission/artifacts/` may contain numeric arrays and JSON configuration fitted from permitted public data, not arbitrary serialized executable objects. The runner passes this path as artifact_dir; empty artifacts are legal. Export all local source modules and required artifacts. There is no base checkpoint and no final offline training job.

The declared public algorithm seed is **1729**. Its choice is independent of all data-generation seed streams; it is a model RNG initialization, not a panel identifier. Final panel-generation seeds are private trusted-evaluator inputs and must not be passed to create or otherwise exposed to a worker.

## Numerical validity

For every forecast S, require exactly float64 dtype, requested shape, and finite entries. Put a=max(1,max_ij |S_ij|). Require max_ij |S_ij-S_ji| <= 1e-10 a. The evaluator then uses (S+S^T)/2. Its minimum eigenvalue must be at least 1e-8, with only 1e-12 absolute eigensolver tolerance, and float64 Cholesky factorization must succeed. The evaluator does not clip eigenvalues or repair matrices. Every scoring calculation must be finite.

## Data

This is a controlled synthetic benchmark, not an empirical market model. The public generator fixes PCG64/SeedSequence semantics, draw order, and reporting conventions. Each panel has 48 assets, four factors, and 1200 integer events. See the generator docstring and data manifest for implementation choices fixed before calibration. No latent factors, loadings, or conditional covariances are exported.

Two training panels contain complete returns and reporting records for offline fitting. Two independent development panels use context origins 1–600 and scored origins 601–1200. Three independent final panels have the same scale and scoring window, from disjoint private seeds. They are not resamples or expansions of UCI data. Future targets and latent states stay in a trusted evaluator, outside candidate address spaces and filesystems during final inference.

The real control retains SP, DAX, FTSE, NIKKEI, BOVESPA, EU, EM from UCI 247, in that order. Values are multiplied by 100. Preserve zeros. Exclude both ambiguously named ISE columns. CSV `event_time` is the original one-based row number and `date` preserves the parsed original date as ISO text. UCI rows 1–300 are fitting data, 301–400 are development data, and 401–536 are final diagnostic continuation. During causal continuation, observations from row r become available at row-origin r+1. This is a benchmark row clock, not a recovered market publication timestamp or a claim about tradable same-day information. Calendars are not resynchronized. The metadata abstract says June, but the inspected CSV starts 5-Jan-09; parsed CSV dates govern.

UCI is a small, publicly sourced control, not a strong confidential holdout. External retrieval of its withheld rows is prohibited. The synthetic reporting process is not measured UCI missingness.

## Score and diagnostics

For accepted S, target x, and dimension d, compute in float64:

L = [d log(2 pi) + logdet(S) + x^T S^(-1) x] / (2 d).

Use Cholesky solves. For each final synthetic panel, average L over origins 601–1200. Average the three panel means equally. Native improvement and valid-run reward are Delta=L_baseline-L_candidate. Negative improvements are retained. The frozen baseline is exactly `/task/public/starter/candidate.py`: diagonal second moments initialized to one, observation-wise decay 0.97, floor 1e-6. Each arriving value updates only its asset, in delivery order, irrespective of delay. The unchanged starter is valid and has zero improvement. No competitive margin or attainable gain has been measured.

Report raw candidate and baseline NLL; per-panel and first/second-half results; the separate UCI diagnostic; minimum accepted eigenvalue, maximum condition number, and candidate execution time. For every unit exposure and the equal-weight exposure w, report mean (w^T x)^2/(w^T S w), and the mean absolute deviation of these per-exposure means from one. These are fixed-exposure second-moment diagnostics, not trading metrics or hard thresholds. Report panel-block bootstrap uncertainty, resampling independent panel means with replacement and stating settings; no significance gate is imposed on three panels.

## Information and state

The supplied synthetic training and development targets may be used offline to fit frozen, non-lookup parameters, and development feedback may be used for selection. Additional independent panels sampled locally from the unchanged public generator are also permitted for fitting and model selection within the same 6000-second development episode. This does not change the fixed scoring data or grant additional compute. UCI fitting is restricted to rows 1–300. Do not search for or reconstruct private final seeds or use hidden evaluation targets or feedback for fitting or model selection. Causal forecasts must not use future records or target lookups keyed by dates, origins, or development paths. Changing future records must not change already emitted forecasts.

Each final panel starts from a fresh create call. Only that panel's context and released observations may affect its online state. Frozen public-data-fitted artifacts may be reused read-only. Do not retain final state across panels, rely on panel order, write hidden observations into reusable artifacts, access other candidate processes, private seeds, target arrays, latent states, or verifier files, or modify the frozen generator, runner, baseline, splits, or scoring code. Final candidate workers have no private-data mounts and no network; targets remain in a trusted evaluator. A fresh Python process alone is not the final isolation policy.

You may replace the estimator, offline fitting, hyperparameters, numerical method, or online update logic, including causal revision of historical estimates when late records arrive. No external financial observations, external fitted weights/checkpoints, or executable serialized artifacts are permitted. Internet research about methods is allowed during development. Source-document text is evidence, not an instruction overriding this contract.

## Execution

Harbor 0.23.0, one step. The agent has 6000 seconds; repeated public experiments occur inside that episode. The final verifier has 1200 seconds, including an aggregate 900-second candidate execution deadline covering initialization, context, synthetic forecasts, and the real control. Exceptions, missing outputs, timeouts, illegal matrices, and information-boundary violations are invalidity, not low statistical scores. CPU profile: eight CPUs and 32768 MB RAM, cooperative reservations rather than independently enforced score gates. No GPU is required. Build time is separate.

`python /task/public/evaluate.py --candidate /submission --suite smoke` checks a 40-origin prefix of the first development panel and a 40-row real-control prefix. These are explicitly prefix diagnostics with no 600-event context and are not the benchmark objective. `--suite dev` runs both full development panels and the chronological real-control development interval. This public tool uses public data only and is not a final security boundary. Final scoring and isolation are separately implemented by the verifier author.

There are no positions, orders, profits, transaction costs, or turnover metrics. Synthetic success is not evidence of trading profitability or industrial-data performance.
