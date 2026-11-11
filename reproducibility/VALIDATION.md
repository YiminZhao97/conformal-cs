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

The [experiment catalog](../experiments/README.md) follows the main text and
appendices of `manuscript.tex` at Overleaf commit `924c128`. All nine retained
generators match their original research implementations for seed 42. Tests
cover independent reference values, persisted-data generation, the paper’s
entropy configurations, catalog access, provenance, and output protection.
These checks do not expand the nine archived method-replay cases above.

The current suite passes 45 tests on Python 3.9 and Python 3.12. All 23
experiment command-line interfaces accept `--help` from outside the repository.
Additional seed-42 checks match archived coverage and interval widths at
`rtol=1e-7`, `atol=1e-8` for scaled exact EB in main Setting 4 and adaptive EB
in HD2. Setting 4 also passes the paper’s original/transformed moment-error
threshold of `1e-6`. On Setting 3, the radius-analysis summary agrees with the
archived coverage, finite widths, and infinite-interval percentages for DRO-CP,
iso-DRL, and WRCP at all six paper radii. These are one-replication checks,
not full-table reproductions or assertions of identical optimizer diagnostics.
