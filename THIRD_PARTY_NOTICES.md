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

The MIT notices found in the supplied conditional-conformal and WRCP reference
repositories are preserved in `licenses/`. These notices apply to their
respective upstream components; they are not a project-wide license selection.
The other supplied reference directories did not contain a license file in the
inspection. Their provenance and redistribution terms need author review before
publishing. No new license has been assigned to the research code by this draft.

The final manuscript title, authors, publication URL/DOI, and preferred citation
must be supplied before adding the final `CITATION.cff`.
