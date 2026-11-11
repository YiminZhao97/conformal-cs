"""Conformal prediction under covariate shift.

All public interval functions return IntervalResult. The manuscript protocols
are available separately in conformal_cs.benchmarks.
"""

from .api import (
    IntervalResult, scp_intervals, wcp_intervals, drp_intervals, cpcg_intervals,
    dro_cp_intervals, iso_drl_intervals, wrcp_intervals,
    entropy_balancing_intervals,
)
from ._legacy.DRP import SplitDRP_Solver, DRPSolution

__version__ = "0.1.0"
__all__ = [
    "IntervalResult", "scp_intervals", "wcp_intervals", "drp_intervals",
    "cpcg_intervals", "dro_cp_intervals", "iso_drl_intervals", "wrcp_intervals",
    "entropy_balancing_intervals", "SplitDRP_Solver", "DRPSolution",
]

