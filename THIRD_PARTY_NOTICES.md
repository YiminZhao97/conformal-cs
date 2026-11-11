# Sources and attribution

The initial package was extracted from the current working files of
`benchmark_conformal_cs`, including uncommitted algorithm updates.
`reproducibility/SOURCE_MANIFEST.json` records source and packaged SHA-256 hashes
and the changes made for packaging. Existing algorithm docstrings and upstream
attribution have been retained.
`experiments/SOURCE_MANIFEST.json` records the additional experiment-source
migration.

| Component | Source identified in the research workspace |
| --- | --- |
| WCP | Tibshirani et al., *Conformal Prediction Under Covariate Shift*, arXiv:1904.06019 |
| DRP | *Doubly robust prediction under covariate shift*, arXiv:2203.01761; local Python implementation of the solver and nuisance stack |
| CPCG | `conditionalconformal` 0.0.5, John Cherian and Isaac Gibbs; https://github.com/jjcherian/conditional-conformal |
| DRO-CP | Cauchois, Gupta, Ali, Duchi, *Robust Validation: Confident Predictions Even When Distributions Shift*, arXiv:2008.04267; local port |
| iso-DRL | Reference implementation associated with arXiv:2407.06867; local conformal implementation |
| WRCP | Ai and Ren, *Not all distributional shifts are equal: Fine-grained robust conformal inference*, arXiv:2402.13042; local port of the reference utility |
| Entropy balancing | Implementation described in this project's manuscript |

This project's original contributions are licensed under the [MIT License](LICENSE).
Third-party components retain their respective copyright notices and license
terms. The MIT notices supplied with the conditional-conformal and WRCP
reference repositories are preserved in [licenses/](licenses/).
The project license does not replace or expand upstream permissions for
third-party code.

The final manuscript title, authors, publication URL/DOI, and preferred citation
must be supplied before adding the final `CITATION.cff`.
