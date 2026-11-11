"""Shared fixed-radius grid for Kang-Schafer robust conformal benchmarks."""

# Keep this grid common across DRO-CP, iso-DRL, and WRCP. The methods use
# different divergences, so equal numeric radii aid comparison but do not define
# equivalent uncertainty sets.
SHARED_ROBUST_RHOS = (0.005, 0.01, 0.015, 0.02, 0.025, 0.05, 0.1)
