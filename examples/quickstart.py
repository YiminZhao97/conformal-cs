"""Run after installing the package: python examples/quickstart.py."""
import numpy as np
from sklearn.linear_model import Ridge
from conformal_cs import scp_intervals, wcp_intervals, dro_cp_intervals

rng = np.random.default_rng(42)
x_source = rng.normal(size=(400, 3))
y_source = x_source[:, 0] + rng.normal(size=400)
x_target = rng.normal(loc=0.3, size=(100, 3))
y_target = x_target[:, 0] + rng.normal(size=100)
model = Ridge().fit(x_source[:200], y_source[:200])
for method in (scp_intervals, wcp_intervals, dro_cp_intervals):
    result = method(model, x_source[200:], y_source[200:], x_target, alpha=0.1)
    print(f"{method.__name__}: coverage={result.coverage(y_target):.3f}, "
          f"mean width={result.mean_width:.3f}")

