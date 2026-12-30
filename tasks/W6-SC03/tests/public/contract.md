# Reaction–diffusion forecasts

The data are controlled Gray–Scott simulations, not laboratory observations. Both a learned surrogate and a numerical or hybrid method are valid submissions.

## Data

`/task/data/train.npz` has `states` of shape `[80,36,2,32,32]` and `params` `[80,2]`, both float32. Channels are U,V; parameters are F,K. Development has 12 trajectories. Final evaluation fits afresh on the 92 public trajectories and forecasts 24 new trajectories. All splits use independent initial conditions and parameter draws in F∈[.025,.055], K∈[.045,.07]. Parameters accompany each trajectory.

The fine simulator uses a periodic 128×128 grid with unit spacing:

`dU/dt = .16*lap(U) - U*V**2 + F*(1-U)`

`dV/dt = .08*lap(V) + U*V**2 - (F+K)*V`

`lap` is the five-point periodic stencil. Integration is Heun RK2 with step 1, without clipping the evolving fields. Initially U=1,V=0, with eight disjoint 5×5 patches set to U=.5,V=.25 and independent uniform ±.005 pixel noise; only the initial fields are clipped to [0,1]. States are recorded at times 256,264,…,536 after warmup and averaged over nonoverlapping 4×4 cells. This is coarse observation of fine dynamics, not a different coarse PDE ground truth.

## Interface

Submit UTF-8 source in `/submission/candidate.py`, with optional Python helpers, at most 16 MiB total. Fitted models, caches and answer tables do not transfer. Export:

- `fit(states, params, seed) -> model`
- `predict(model, history, params) -> forecasts`

History has shape `[N,4,2,32,32]`; parameters `[N,2]`; output must be finite floating values `[N,32,2,32,32]`, including the correctly shaped empty batch. All 32 future frames are predicted from the four observed frames. Fitting occurs before any query history is delivered. NumPy, SciPy and scikit-learn methods, or your own numerical implementation, are permitted. Predictions are requested in batches of two. No future state is supplied.

## Score and resources

For each trajectory and species, compute RMSE over all 32 future times and pixels, divided by the RMS of its true future values plus .01. The primary error is the equal mean over trajectories and species; lower is better. Diagnostics include the first/last eight forecast steps, the per-step RMSE and field mass. Reward is `1/(1+error)`. Finite inaccurate predictions remain valid.

The episode uses four CPU cores and 32 GiB RAM without network or GPU. Fitting may take up to 900 seconds; the total candidate lifecycle allows 1050 seconds. Prediction allows 1.25 seconds per query trajectory (15 seconds development, 30 final), measured by the trusted parent around each prediction exchange, including transfer and IPC. The complete episode is 6000 seconds for agent work plus 1200 for verification. These are evaluation limits; initial author-side fine simulation is separate.

The canonical numerical image contains Python 3.12.3, NumPy 2.2.6, SciPy 1.15.3 and scikit-learn 1.7.2. `/task/starter/candidate.py` is an available physical baseline. Development feedback and final scoring share the same metric.
