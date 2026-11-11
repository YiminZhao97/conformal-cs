"""
CPCG (Conditional Conformal Prediction with Conditional Guarantees) Utilities.

Provides phi_fn and infinite_params configuration for different experiment modes:
- 'groups': Indicator-based phi function for group-wise conditional coverage
- 'shifts': Gaussian density-based phi function for shift-aware coverage
- 'agnostic': Intercept-only phi with RKHS kernel for distribution-free coverage
"""

import numpy as np
import cvxpy as cp
from scipy.stats import norm
from sklearn.metrics.pairwise import pairwise_kernels
from sklearn.model_selection import KFold
from conditionalconformal.synthetic_data import indicator_matrix
from conditionalconformal.condconf import setup_cvx_problem_calib


def get_cpcg_config(experiment, disc=None, eval_locs=None, eval_scale=0.2,
                    other_locs=None, other_scale=1.0,
                    kernel='rbf', gamma=12.5, lam=0.005):
    """
    Return (phi_fn, infinite_params) for the chosen experiment mode.

    Parameters
    ----------
    experiment : str
        One of 'groups', 'shifts', 'agnostic'.
    disc : array-like, optional
        Discretization endpoints for 'groups' mode.
        Default: np.arange(0, 5.5, 0.5).
    eval_locs : list of float, optional
        Centers for narrow Gaussians in 'shifts' mode. Default: [1.5, 3.5].
    eval_scale : float
        Scale for narrow Gaussians. Default: 0.2.
    other_locs : list of float, optional
        Centers for wide Gaussians in 'shifts' mode. Default: [0.5, 2.5, 4.5].
    other_scale : float
        Scale for wide Gaussians. Default: 1.0.
    kernel : str
        Kernel type for 'agnostic' mode. Default: 'rbf'.
    gamma : float
        Kernel gamma for 'agnostic' mode. Default: 12.5.
    lam : float
        Regularization lambda for 'agnostic' mode. Default: 0.005.

    Returns
    -------
    phi_fn : callable
        Feature map function taking x (n, d) and returning (n, k) matrix.
    infinite_params : dict
        RKHS parameters for CondConf (empty dict for groups/shifts).
    """
    if experiment == 'groups':
        if disc is None:
            disc = np.arange(0, 5.5, 0.5)

        def phi_fn(x):
            return indicator_matrix(x, disc)

        infinite_params = {}

    elif experiment == 'shifts':
        if eval_locs is None:
            eval_locs = [1.5, 3.5]
        if other_locs is None:
            other_locs = [0.5, 2.5, 4.5]

        def phi_fn(x):
            shifts = [norm.pdf(x, loc=loc, scale=eval_scale).reshape(-1, 1)
                      for loc in eval_locs]
            shifts.extend([norm.pdf(x, loc=loc, scale=other_scale).reshape(-1, 1)
                           for loc in other_locs])
            shifts.append(np.ones((x.shape[0], 1)))
            return np.concatenate(shifts, axis=1)

        infinite_params = {}

    elif experiment == 'agnostic':
        def phi_fn(x):
            return np.ones((x.shape[0], 1))

        infinite_params = {'kernel': kernel, 'gamma': gamma, 'lambda': lam}

    else:
        raise ValueError(f"Invalid experiment: {experiment}. "
                         f"Choose from 'groups', 'shifts', 'agnostic'.")

    return phi_fn, infinite_params


def runCV(XCalib, scoresCalib, kernel, gamma, alpha, k, minRad, maxRad, numRad, phiCalib):
    """Cross-validation to select RKHS regularization radius.

    Searches over radii = linspace(minRad, maxRad, numRad) and selects the
    radius that minimizes the k-fold pinball loss. The corresponding
    regularization parameter is lambda = 1/radius.

    Uses SCS as fallback solver when MOSEK is not installed.

    Parameters
    ----------
    XCalib : np.ndarray, shape (n, d)
        Calibration features.
    scoresCalib : np.ndarray, shape (n,)
        Conformity scores on calibration data.
    kernel : str
        Kernel type (e.g. 'rbf').
    gamma : float
        Kernel bandwidth parameter.
    alpha : float
        Miscoverage level.
    k : int
        Number of CV folds.
    minRad, maxRad : float
        Search range for radius.
    numRad : int
        Number of radii to evaluate.
    phiCalib : np.ndarray, shape (n, p)
        Phi function evaluated on calibration data.

    Returns
    -------
    allLosses : np.ndarray, shape (numRad,)
        Average pinball loss for each radius.
    radii : np.ndarray, shape (numRad,)
        Candidate radii searched.
    """
    radii = np.linspace(minRad, maxRad, numRad)

    folds = KFold(n_splits=k, shuffle=True)
    Klist = []
    for i, (trainIndex, testIndex) in enumerate(folds.split(XCalib)):
        Klist.append(pairwise_kernels(
            X=XCalib[testIndex, :],
            Y=XCalib[trainIndex, :],
            metric=kernel,
            gamma=gamma
        ))

    allLosses = np.zeros(len(radii))
    countR = 0
    for radius in radii:
        for i, (trainIndex, testIndex) in enumerate(folds.split(XCalib)):
            prob = setup_cvx_problem_calib(
                1 - alpha, XCalib[trainIndex, :], scoresCalib[trainIndex],
                phiCalib[trainIndex, :],
                {'kernel': 'rbf', 'gamma': gamma, 'lambda': 1 / radius}
            )
            if "MOSEK" in cp.installed_solvers():
                prob.solve(solver="MOSEK")
            else:
                prob.solve(solver="SCS")
            resid = (scoresCalib[testIndex] -
                     Klist[i] @ prob.var_dict['weights'].value -
                     phiCalib[testIndex, :] @ prob.constraints[2].dual_value)
            loss = sum(0.5 * np.abs(resid) + (1 - alpha - 0.5) * resid) * (1 / len(testIndex))

            allLosses[countR] = allLosses[countR] + loss / k

        countR = countR + 1

    return allLosses, radii
