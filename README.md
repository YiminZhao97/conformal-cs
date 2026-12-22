# conformal-cs

Eight conformal prediction methods for continuous outcome under covariate shift:
SCP, WCP, DRP, CPCG, DRO-CP, iso-DRL, WRCP, and entropy balancing.

This repository packages the manuscript implementations and includes portable
benchmark protocols and archived-result verification. See
[reproducibility](reproducibility/README.md) for the tested scope and results.

The package includes tests for the public APIs and experiment entry points. See the
[validation scope](reproducibility/VALIDATION.md) for the archived simulation
settings, data regeneration checks, and CPCG target counts evaluated.

## Install

```bash
git clone https://github.com/YiminZhao97/conformal-cs.git
cd conformal-cs
python -m pip install .
# All eight methods, including CPCG and optimization dependencies:
python -m pip install '.[all]'
# Reproduce the original numerical dependency versions:
python -m pip install -c reproducibility/constraints.txt '.[all,dev]'
```

This initial release supports Python 3.9–3.12 and NumPy 1.x.
The manuscript environment uses Python 3.9.
This project has not been uploaded to PyPI; install it from this repository.

## Example

```python
from conformal_cs import wcp_intervals

# model is already fitted on separate source training data.
result = wcp_intervals(model, X_cal, y_cal, X_target, alpha=0.1)
lower, upper = result.lower, result.upper
```

Run `python examples/quickstart.py` for a complete synthetic example.
All public adapters return `IntervalResult` with `lower`, `upper`, `widths`,
`mean_width`, and method-specific `diagnostics`. `coverage(y)` evaluates
intervals after prediction; target labels are never prediction inputs.

| Method | Public function | Additional configuration |
| --- | --- | --- |
| SCP | `scp_intervals` | `quantile_method` |
| WCP | `wcp_intervals` | Logistic or random forest propensity model |
| DRP | `drp_intervals` | Configured `SplitDRP_Solver` and root bracket |
| CPCG | `cpcg_intervals` | `cpcg` extra; RKHS/feature configuration |
| DRO-CP | `dro_cp_intervals` | `rho`, divergence |
| iso-DRL | `iso_drl_intervals` | `rho`, risk split, seed |
| WRCP | `wrcp_intervals` | `rho`, propensity model, seed |
| Entropy balancing | `entropy_balancing_intervals` | `optimization` extra; moments, tolerance |

EB uses one weighted empirical quantile of calibration scores for all target
observations. It adds neither a test-point mass nor an infinite score. The
former `K` argument is deprecated and ignored; passing it emits a
`DeprecationWarning`. The balancing constraints and solver diagnostics are
unchanged.

## User-specified regression scores

You can supply any already fitted prediction model. With the default absolute
residual score, it only needs `predict(X)` returning one prediction per row.
No score or interval callback is needed for the default:

```python
from conformal_cs import entropy_balancing_intervals

result = entropy_balancing_intervals(model, X_cal, y_cal, X_target, alpha=0.1)
```

For a custom score, pass two Python functions. For example, squared residuals
require taking the square root of the calibrated score threshold:

```python
import numpy as np

def my_score(model, X, y):
    return (y - model.predict(X)) ** 2

def my_interval(model, X, threshold):
    prediction = model.predict(X)
    radius = np.sqrt(threshold)
    return prediction - radius, prediction + radius

result = entropy_balancing_intervals(
    model, X_cal, y_cal, X_target, alpha=0.1,
    score_fn=my_score, interval_fn=my_interval,
)
```

`score_fn(model, X, y)` returns finite scores with shape `(n_samples,)`;
larger values indicate worse conformity. `interval_fn(model, X, threshold)`
returns `(lower, upper)`, each with shape `(n_samples,)`, representing
`{y: score_fn(model, x, y) <= threshold}`. The threshold can be scalar or
one value per row and can be infinite. Both functions must be supplied
together. Model fitting, including any scale or quantile models used by the
callbacks, must happen separately from calibration.

This interface is available for SCP, WCP, DRO-CP, iso-DRL, WRCP, EB, and CPCG.
DRP already accepts precomputed scores in its configured solver; supply those
scores for both solver splits and pass the matching `interval_fn` to
`drp_intervals`. See [custom-score details](METHODS.md#custom-regression-scores)
for DRP, CPCG search bounds, and the supported interval shapes. Run
`python examples/custom_scores.py` for a complete example with fitted models
and covariate-dependent interval widths. Classification prediction sets are
not part of this interface.

See [method details](METHODS.md), including manuscript-specific conventions,
fallback behavior, and the distinction between the public adapters and exact
benchmark protocols. Equal numeric robustness radii across different
divergences do not describe equivalent uncertainty sets. Empirical agreement
with archived results does not establish theoretical coverage guarantees.

## Method papers

The references below follow the method citations in our manuscript. Please
also cite the relevant method papers when using their implementations.

| Method | Reference |
| --- | --- |
| SCP | Angelopoulos and Bates (2023). [Conformal Prediction: A Gentle Introduction](https://doi.org/10.1561/2200000101). |
| WCP | Tibshirani et al. (2019). [Conformal Prediction Under Covariate Shift](https://arxiv.org/abs/1904.06019). |
| DRP | Yang et al. (2024). [Doubly Robust Calibration of Prediction Sets under Covariate Shift](https://arxiv.org/abs/2203.01761). |
| CPCG | Gibbs et al. (2025). [Conformal Prediction with Conditional Guarantees](https://arxiv.org/abs/2305.12616). |
| DRO-CP | Cauchois et al. (2024). [Robust Validation: Confident Predictions Even When Distributions Shift](https://arxiv.org/abs/2008.04267). |
| iso-DRL | Gui et al. (2024). [Distributionally robust risk evaluation with an isotonic constraint](https://arxiv.org/abs/2407.06867). |
| WRCP | Ai and Ren (2024). [Not all distributional shifts are equal: Fine-grained robust conformal inference](https://arxiv.org/abs/2402.13042). |
| Entropy balancing | Zhao and Percival (2017). [Entropy Balancing is Doubly Robust](https://arxiv.org/abs/1501.03571). Chan et al. (2016). [Globally Efficient Non-Parametric Inference of Average Treatment Effects by Empirical Balancing Calibration Weighting](https://doi.org/10.1111/rssb.12129). |

The SCP reference is the introductory overview cited in our manuscript.
Our entropy-balancing conformal procedure adapts the moment-balancing methods
in the two references above to conformal calibration.

## Development

```bash
python -m pip install -e '.[all,dev]'
python -m pytest
python -m build
python -m twine check dist/*
python reproducibility/check_release.py
```

The original numerical modules are retained in `conformal_cs._legacy` with
source hashes. Benchmarks import only the installed package and accept data
paths; they do not depend on the original research workspace.

## Experiments

The [experiment guide](experiments/README.md) organizes the research scripts into
`low_dim/`, `high_dim/`, `real_data/`, and `sensitivity_analysis/`. It includes
the paper’s four main low-dimensional settings, three high-dimensional settings,
Communities and Crime, and the sensitivity analyses and appendix variants.
The [high-dimensional replication guide](experiments/high_dim/README.md)
uses a shift norm of 1.5 for HD1 and 2.0 for HD2 and HD3.

```bash
python -m pip install -c reproducibility/constraints.txt '.[all,experiments]'
python experiments/run_simulation.py --list-settings
python experiments/run_simulation.py --setting low_dim/setting3 \
  --n-reps 3 --methods core dro_cp iso_drl wrcp entropy --output /tmp/low3
```

The paper experiment sources and the sampled archived-result validation have
separate scopes; see the experiment guide for input requirements and run commands.

## Citation

If you use this package or benchmark in your research, please cite our
accompanying paper. The preprint is not yet available on arXiv; its link and
BibTeX entry will be added here once posted.

<!-- TODO: Add the benchmark paper's arXiv link and BibTeX citation. -->

## License and attribution

This project is licensed under the [MIT License](LICENSE).
Third-party components retain their respective copyright notices and license
terms. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for sources and notices.
