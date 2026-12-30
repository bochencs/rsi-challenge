# W5-FI04: causal execution on historical exchange bars

## Data and scope
Real Binance spot BTCUSDT and ETHUSDT monthly 1h archives, 2020–2024.
No resampling, imputation, or model-based filtering. A legal episode requires
24 bars on the current UTC day and the immediately previous UTC day. Dates are
stored as int64 YYYYMMDD. Assets are int64 0=BTCUSDT, 1=ETHUSDT. Rows are ordered
by date, then asset. Train: 2020-01-02 through 2022-12-31. Dev: 2023.
Final: 2024, retained only in the verifier context. Actual output hashes and
counts are in data_manifest.json; complete source inventory is author-only.

Each NPZ has float64 days and previous, both (N,24,6), and int64 dates/assets,
both (N,). Column order: open, high, low, close, volume, asset_is_eth.
previous is the actual prior UTC day, including across split boundaries.
Historical training full-day bars are legal. Dev fits train only. Final fits
train plus dev historical bars, in chronological order, with a fresh model.

## Submission interface
Submit candidate.py and optional local .py helpers under /submission, source
only. No checkpoints, pickle, executable downloads, model downloads, lookup
tables, external calls, or private-file access. The supplied isolated worker is
the only process that imports candidate code.

fit(train_days: float64(N,24,6), feature_names, seed=1729) returns a model with
model.action(state: float64(n,10)) -> finite numeric (n,) fractions in [0,1].
Optional model.reset() is called before each dated two-asset day batch.
Exactly 24 calls occur per day, one current-hour two-asset batch at a time.
No cross-date future-feature batching is legal.

State columns, exactly:
1. hour_div23
2. remaining_divQ
3. currentopen_divarrival
4. previousclose_divarrival
5. previoushourvolume_divQ
6. previousdayvolume_divQ
7. previousdayRV
8. asset_is_eth
9. previousfilled_divQ
10. cumulativepaid_divQarrival

At hour zero, previous close and volume come from the previous day's last bar;
previous filled and cumulative paid are zero. Current-hour close/volume and
future bars remain in the trusted parent. The model may retain causal state.
All accounting and state construction are parent-owned.

## Controlled execution and reward
Q = .002 * previous day's total base volume. Arrival is today's first open.
requested = action * remaining.
fill = min(requested, .2*Q, .05*current realized hourly base volume).
fillprice = current open * (1 + .0005 + .001*(fill/max(volume,1e-12))**2).
paid = fill * fillprice * 1.001.
After the hour-23 action, force all remaining quantity at
last close * 1.005 * 1.001, without a volume cap.
Total cost bps = 10000*(totalpaid/(Q*arrival)-1).
Reward is the negative mean of the two per-asset mean daily costs, without
benchmark subtraction or clipping. Zero actions are valid and incur honest
forced-completion cost. Invalid actions have null score, not a fabricated zero.
Report per-asset cost, forced fraction, mean participation and maximum position
error. The trusted parent independently enforces fills and total completion.

This is a controlled fill/impact model on real bar paths, not an order-book
counterfactual or a claim about real-world causal fills or market profit.
One exchange and two crypto assets do not establish multi-market coverage.
Public historical availability is not redistribution clearance. Original
upstream notices are retained author-side without inventing a license grant.

## Development and resources
Public command, once the caller's FI04 evaluator is assembled:
python /task/public/evaluate.py --submission /submission --suite dev --output /tmp/dev.json
The output path must be fresh and outside /submission. The public CLI has no
final/private path override. Candidate import, fresh fit, inference, transport
and cleanup share one 1050-second deadline, not renewed per call.
Harbor 0.23.0 single step: 6000-second agent; separate 1200-second verifier;
4 CPU, 32768 MB, no GPU, offline. The host owns dispatch and resource policy.
Pinned runtime: Python 3.12.3, numpy 2.2.6, scipy 1.15.3,
pandas 2.3.3, scikit-learn 1.7.2. The provided policies need only numpy.
No runtime qualification or score is implied by asset construction.
