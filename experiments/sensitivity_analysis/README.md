# Sensitivity analyses and appendix experiments

| Directory | Paper analysis |
| --- | --- |
| [propensity_score_model](propensity_score_model/README.md) | Logistic versus default propensity models on Setting 3 |
| [radius](radius/README.md) | Six robustness radii on Setting 3, with logistic propensity models |
| [computation_time](computation_time/README.md) | Ten repetitions on Setting 3, using four workers |
| [setting4_small_sample](setting4_small_sample/README.md) | Appendix DRP sample-size comparison: 500/200 versus the main 3,000/2,000 design |
| [correlated_covariates](correlated_covariates/README.md) | Appendix Setting 3 extension with Gaussian equicorrelation 0.2 |

The main sensitivity analyses and the appendix variants use 500 replications;
the computation-time study uses ten. Generate saved inputs with the common
runner’s `--generate-only` or `--write-legacy` option. The propensity analysis
also needs baseline result dictionaries; its guide shows how to produce them.
