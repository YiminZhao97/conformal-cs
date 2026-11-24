# Method interfaces and manuscript conventions

The public functions accept a fitted model with `predict(X)`, NumPy feature
matrices, and a one-dimensional calibration response array. Except for DRP,
the shared call pattern is
`function(model, X_cal, y_cal, X_target, alpha=0.1, ...)`.
Train the outcome model separately. Target responses are used only to evaluate
the resulting intervals. Weight estimation in WCP, WRCP, and entropy balancing
depends on the supplied batch of target covariates, so changing that batch can
change intervals.

## Custom regression scores

Except for DRP's preconfigured solver interface, all public adapters accept
the optional pair `score_fn` and `interval_fn`. Omitting both retains absolute
residuals and symmetric intervals. Passing only one raises an error.

- `score_fn(model, X, y)` returns a finite NumPy-compatible array of shape
  `(n_samples,)`. Scores may be negative; larger scores mean worse conformity.
- `interval_fn(model, X, threshold)` returns a tuple `(lower, upper)`, each an
  array of shape `(n_samples,)`. It must invert the same score: the interval
  must equal the score sublevel set at that threshold. A threshold is either
  a scalar or an array of shape `(n_samples,)`. Handle positive infinity when
  the calibration method can select an infinite score.
- Callbacks receive the fitted model unchanged and two-dimensional feature
  batches. A custom model need not expose `predict` if the callbacks use a
  different prediction interface. Fit all outcome, scale, and quantile models
  separately from calibration, and keep callbacks deterministic during a call.

The package checks shapes, finite calibration scores, NaN endpoints, and
endpoint ordering. It cannot verify the mathematical equivalence of arbitrary
user callbacks. The interval API supports nonempty connected intervals,
including asymmetric and one-sided intervals with infinite endpoints. Scores
whose sublevel sets are empty or disconnected require a different result
representation and are not supported here. In particular, an unclipped CQR
score can sometimes produce an empty interval; returning reversed endpoints
raises an error.

Calibration and robustness corrections operate in **score units**; inversion
then converts the cutoff to outcome units. A nonlinear score transformation
can change results when a method interpolates scores (such as SCP's default
`benchmark` quantile). iso-DRL uses the custom score and inverse for both its
internal risk audit and final target intervals. EB still computes one common
score cutoff; a custom inverse can give covariate-dependent outcome widths.

**DRP:** compute your chosen score on the labeled nuisance-training and
validation splits before configuring the solver, then pass its matching
inverse to `drp_intervals`:

```python
solver.set_m_training(X_m, my_score(model, X_m, y_m))
solver.set_validation(X_val, domain_val,
                      my_score(model, X_val[domain_val == 0], y_val_source))
result = drp_intervals(model, X_target, solver=solver,
                       init_bracket=(score_lo, score_hi), interval_fn=my_interval)
```

The propensity fit and source/target splits are still required as in
`examples/drp.py`. There is no `score_fn` argument on `drp_intervals`, because
that adapter receives a solver with scores already stored, rather than
calibration outcomes. Set `score_lower_bound=None` when constructing
`SplitDRP_Solver` for scores that can be negative (or supply their known finite
lower bound). Its default bound is zero. The root bracket and tolerance must
use the same score units. You may also construct the solver with
`constant_cdf=True`: if root expansion leaves the training score range, it
evaluates the conditional empirical CDF as zero or one instead of fitting a
classifier with only one class. This is opt-in; the default `False` preserves
the original classifier failure behavior and the manuscript runner's
historical fallback. Failed root finding remains an error in the public API.

**CPCG:** the same callbacks are used for calibration and inversion. You can
set `score_bounds=(lower, upper)` to control the approximate search bracket in
score units, including negative bounds. With absolute residuals the default
bracket remains `[0, 2 * max(max_calibration_score, 1e-8)]`. For a custom score
the lower bound is `min(0, min_calibration_score)` and the upper bound is
`max_calibration_score + max(score_range, abs(max_calibration_score), 1e-8)`.
These data-based bounds are a search heuristic; supply a suitable bracket
when your score requires a wider range. This remains the existing approximate
backend inversion, not an exact solver.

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
  maximum calibration residual as the backend `S_max` (which the backend
  doubles for its search upper bound). It uses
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
