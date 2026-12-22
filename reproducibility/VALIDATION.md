# Validation scope

The initial package validation passed 32 tests on Python 3.9 and Python 3.12 with the documented
dependency constraints. Tests cover public adapters, archived input fixtures,
source checksums, optional imports, infinite intervals, quantile conventions,
seed handling, and failure reporting. Wheel and source-distribution checks
verify packaged source files, fixtures, and third-party notices.

## Archived simulation checks

Replay checks were run on the first three archived replications (seeds 42, 43,
44) in low-dimensional settings 1 and 3 and high-dimensional setting 1
(400 features). Calibration sets were kept complete.

| Method | Evaluated scope |
| --- | --- |
| SCP, WCP, DRP | All targets in nine replications |
| DRO-CP | All targets in nine replications; six radii and OLS/SVM variants |
| iso-DRL, WRCP | All targets in nine replications; six radii |
| Entropy balancing | All targets in nine replications; fixed low-dimensional and adaptive high-dimensional configurations |
| CPCG | All 200 targets in each of three high-dimensional replications; the first 16 targets in each of six low-dimensional replications |

The replay utility compares widths, empirical coverage, nonfinite masks, and
available method diagnostics. Its JSON output
records each comparison and the overall status for the environment used.
See [the replay instructions](README.md#archived-result-replay) for numerical
tolerances, commands, and report interpretation.

The low-dimensional CPCG checks cover a target prefix with full calibration.
Prefix coverage is reconstructed from archived widths, fitted Ridge
coefficients, and target responses. Full low-dimensional CPCG coverage
statistics were not rerun. CPCG checks use the dedicated RKHS archive.

## Simulation inputs and limits

All 1,500 saved datasets across these three settings agree numerically with the
included generators at rtol=atol=1e-12. Input regeneration was checked separately
from the sampled method replays.

Nine sampled method replications do not establish reproduction of every
500-replication experiment or the manuscript's real-data tables. The bundled
fixtures, source manifests, dependency constraints, and replay utilities allow
the documented checks to be repeated in another environment.

## Paper experiment sources

The [experiment catalog](../experiments/README.md) originally followed
`manuscript.tex` at Overleaf commit `924c128`. The historical HD2 and HD3
checks in this section and the November EB update used a shift norm of 3.0.
The revised defaults and validation are described below. All nine retained
generators were checked against the original research implementations for seed 42. Tests
cover independent reference values, persisted-data generation, the paper’s
entropy configurations, catalog access, provenance, and output protection.
These checks do not expand the nine archived method-replay cases above.

Before the calibration-only EB update, the suite passed 45 tests on Python 3.9 and Python 3.12. All 23
experiment command-line interfaces accept `--help` from outside the repository.
Additional seed-42 checks match archived coverage and interval widths at
`rtol=1e-7`, `atol=1e-8` for scaled exact EB in main Setting 4 and adaptive EB
in HD2. Setting 4 also passes the paper’s original/transformed moment-error
threshold of `1e-6`. On Setting 3, the radius-analysis summary agrees with the
archived coverage, finite widths, and infinite-interval percentages for DRO-CP,
iso-DRL, and WRCP at all six paper radii. These are one-replication checks,
not full-table reproductions or assertions of identical optimizer diagnostics.

## Calibration-only EB update (November 23, 2026)

EB now uses one weighted calibration-score quantile for all target observations,
without kNN, a test-point mass, or an infinite-score atom. The weight-solving
protocols, training/calibration splits, and tolerance selection are unchanged.
The historical EB checks above refer to the earlier kNN convention.

The updated suite passed all 49 tests on Python 3.9. New tests verify the common
quantile, finite cutoffs at high quantile levels, fewer than ten calibration
observations, the deprecated `K` argument, and rejection of historical kNN
checkpoints by resumable runners. All nine bundled EB replay cases also passed
against independently saved calibration-only expectations.

An additional replay checked the first three saved replications in each of all
twelve manuscript configurations: four low-dimensional settings, three
high-dimensional settings, the correlated-covariate experiment, and four
Communities and Crime partitions. All 36 replications matched the frozen
no-kNN rerun exactly in target coverage and every interval width (maximum
absolute width error zero), with no fallback. Adaptive tolerances also matched.
This package check samples the completed 8,000-replication no-kNN rerun; it does
not repeat all 8,000 weight solves. The updated suite has not been rerun on
Python 3.12.

In the research workspace, machine-readable reports and the replay script are
saved under `progress/eb-no-knn-update-20261123/`; the full paired rerun and
input/source provenance are under `progress/eb-no-knn-20261122/`.

## User-specified regression scores (November 23, 2026)

The suite now passes all 95 tests on Python 3.9 (source installation) and
Python 3.12 (the newly built wheel). The 46 added checks cover explicit versus
default absolute residuals, signed scores, squared-score interpolation,
asymmetric covariate-scaled intervals, infinite cutoffs, callback validation,
iso-DRL's internal risk audit, DRP root expansion, and CPCG score bounds and
inverse feature shapes. The default, custom-score, and DRP examples run
successfully. Build, distribution metadata, source, and fixture checks pass.

The suite retains the six public-adapter comparisons against the complete
low-dimensional Setting 1, replication 0 fixture. Additional core-method
replays (SCP, WCP, DRP) match all targets in low-dimensional Setting 1 and
high-dimensional Setting 1, replication 0, with exact coverage and the
documented width tolerances. DRP's new constant-CDF option is explicitly
opt-in so default classifier failures and historical benchmark fallbacks
remain unchanged. These checks do not rerun every manuscript experiment.

Local reports are written to `reproducibility/reports/custom-scores-pytest.xml`,
`custom-scores-py312-pytest.xml`, and `custom-score-core-replay.json`.

## HD2 and HD3 shift norm (December 21, 2026)

The [high-dimensional experiments](../experiments/high_dim/README.md) use
`GAMMA = 2.0` for HD2 and HD3 and retain 1.5 for HD1. For both revised
settings, all 500 seeds (42 through 541) yielded identical source, target
pool, and resampled target arrays to the original generators called with
explicit `gamma=2.0`. The per-seed distinct target counts, target-pool
effective sample sizes, and independently computed SCP coverage matched
the saved simulation results.

At seed 42, the command-line runner also reproduced coverage, finite
interval counts, and sums of finite widths for 21 configurations in each
setting. These included EB, the six radii for each of DRO-CP, iso-DRL and
WRCP, and both adaptive DRO-CP choices. The checks compared coverage and
counts exactly and used `rtol=1e-7` and `atol=1e-8` for width sums.
The seed-42 generator references in `tests/experiment_reference.json` use
the original research generators with the revised shift norm.
