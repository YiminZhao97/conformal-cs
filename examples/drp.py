"""Explicit DRP data splits with inexpensive user-supplied nuisance learners.

The manuscript benchmark instead uses the preserved SuperLearner-like stack
and its historical data reuse and median fallback. This is an API example.
"""
import numpy as np
from sklearn.linear_model import Ridge, LogisticRegression
from conformal_cs import SplitDRP_Solver, drp_intervals

rng = np.random.default_rng(29)
x = rng.normal(size=(600, 3))
y = x[:, 0] + rng.normal(size=600)
target = rng.normal(loc=0.2, size=(300, 3))
model = Ridge().fit(x[:200], y[:200])
scores = np.abs(y[200:] - model.predict(x[200:]))
solver = SplitDRP_Solver(alpha=0.1, sl_pi=LogisticRegression(),
                         sl_m=LogisticRegression())
solver.fit_pi(np.vstack([x[200:400], target[:150]]),
              np.r_[np.zeros(200), np.ones(150)])
solver.set_m_training(x[200:400], scores[:200])
solver.set_validation(np.vstack([x[400:], target[150:]]),
                      np.r_[np.zeros(200), np.ones(150)], scores[200:])
result = drp_intervals(model, target, solver=solver,
                       init_bracket=tuple(np.quantile(scores[:200], [0.1, 0.98])))
print(f"Mean width: {result.mean_width:.3f}")
print(result.diagnostics)

