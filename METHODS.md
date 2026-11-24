# Method interfaces and manuscript conventions

The public functions accept a fitted model with `predict(X)`, NumPy feature
matrices, and a one-dimensional calibration response array. Except for DRP,
the shared call pattern is
`function(model, X_cal, y_cal, X_target, alpha=0.1, ...)`.
Train the outcome model separately. Target responses are used only to evaluate
the resulting intervals. Weight estimation in WCP, WRCP, and entropy balancing
depends on the supplied batch of target covariates, so changing that batch can
change intervals.

## Numerical conventions

- **SCP:** the default `quantile_method="benchmark"` preserves the archived
  runner's interpolated `np.quantile(scores, ceil((n+1)*(1-alpha))/n)`. This is
  not identical to selecting the conformal order statistic. Select
  `quantile_method="order_statistic"` for that alternative. The public adapter
  returns infinite intervals when the rank exceeds calibration sample size;
  the preserved runner historically raises on a quantile level greater than 1.
- **WCP:** logistic propensity estimation and clipping at 0.01 by default;
  an infinite test score is included in the weighted quantile. A random forest
  option is also available.
- **DRP:** `SplitDRP_Solver` exposes propensity fitting, conditional score
  distribution fitting, validation, and root finding. The default nuisance
  learner is the original logistic/random forest/gradient boosting stack.
  `drp_intervals` requires an explicitly configured solver and raises if root
  finding fails. `examples/drp.py` demonstrates custom nuisance learners.
- **CPCG:** default `agnostic` mode uses an intercept basis plus RBF RKHS,
  gamma 12.5, lambda 0.005, approximate inversion (`exact=False`), and the
  maximum calibration residual as the search upper bound. It uses
  `conditionalconformal==0.0.5`. The two original caching optimizations operate
  on a private backend instance; importing this package does not patch the
  external backend. The public adapter raises on solver failures. Its calls
  are serialized; benchmark parallelism should use processes.
- **DRO-CP:** chi-squared divergence by default, with the existing closed-form
  radius inflation and `higher` quantile convention. Original data-driven
  OLS/SVM radius methods remain in `_legacy.DRO_CP` and the benchmark runner.
- **iso-DRL:** KL divergence and isotonic projection over estimated density
  ratios. Half of the supplied calibration set is reserved for the risk
  calculation by default. `random_state` controls the split and propensity fit;
  `optimizer_random_state` controls the KL optimizer's random initialization.
  Both default to 0 in the public adapter. The preserved runners use the global
  NumPy RNG for optimization, as before. To reproduce a later archived radius
  through the public adapter, set `optimizer_random_state=None` and replay the
  preceding fits in the archived RNG/radius order.
- **WRCP:** KL radius inflation with logistic cross-validation propensity
  estimation and an infinite test score. The public adapter defaults to seed 0;
  the benchmark runner retains its original global NumPy seed sequence by
  passing `random_state=None`. The packaged classifier now forwards an explicit
  seed to `LogisticRegressionCV`; previously that argument was ignored in CV
  mode. The `None` path used by archived benchmarks is unchanged. Reproducing
  a later radius requires the preceding fits in the archived radius order.
- **Entropy balancing:** first and raw second moments (`moment="both"`),
  and exact moment constraints by default. One weighted empirical quantile of
  the calibration scores is used for every target observation, without an
  appended infinity atom, test-point mass, or sample-size adjustment to the
  quantile level. `K` is deprecated and ignored. High-dimensional runs select the smallest
  feasible tolerance on a prespecified grid; use the adaptive benchmark runner
  to reproduce those results. Solver status and fallback indicators are
  available in `IntervalResult.diagnostics`.

  The updated EB fixtures come from the completed calibration-only rerun.
  The earlier kNN results use a different quantile convention. Resumable EB
  runners reject older result files rather than mixing the two conventions.

Infinite intervals are retained, including in widths and empirical coverage.
Reported mean widths can therefore be infinite. The archived per-replication
`*_width` statistic is a **median**, while `*_widths_all` stores all pointwise
widths; the verifier checks both.

## Manuscript compatibility

`conformal_cs.benchmarks` preserves the historical train/calibration splits,
Ridge(alpha=1), random seed sequence, nuisance training, and fallback rules.
In particular, the DRP benchmark fits its propensity model on pooled covariates
and supplies all labeled residuals to its conditional score model. It uses a
median-residual fallback after unsuccessful root finding. The DRO-CP OLS/SVM
and iso-DRL benchmark runners also retain their historical SCP fallbacks.
Agreement with an archive verifies the stored procedure, including any fallback;
it does not certify that every optimization converged or validate theoretical
coverage claims. The strict public DRP/CPCG adapters expose failures directly.

The original shared radius constant now includes 0.1. The checked archives used
`[0.005, 0.01, 0.015, 0.02, 0.025, 0.05]`. The verification script reads the
archived grid explicitly. `experiments/run_simulation.py` also uses that six-value
grid by default, with `--rhos` available for other grids. Direct calls to the preserved runners without a grid retain the current
seven-value default.

The legacy intercept-only CPCG stored in `benchmark_results.npy` is not the
dedicated RKHS CPCG in the manuscript comparison. Verification uses the separate
`cpcg_benchmark_results.npy` artifact.

This initial validation covers the three bundled synthetic settings. Other
real-data experiments, other CPCG modes/CV tuning, and every legacy helper are
not covered by the release's archived-result audit.

The [experiment catalog](experiments/README.md) now includes the remaining
simulation designs, real-data workflows, and sensitivity analyses. Its source
and generator checks are recorded separately from this archived-result audit.
