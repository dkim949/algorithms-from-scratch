"""Synthetic control by constrained least squares.

Idea
----
Build a comparison for one treated unit as a weighted average of donor
units. The weights are chosen on the pre-treatment periods. They are
non-negative and sum to one, so the comparison stays inside the convex
hull of the donors.

Math
----
Donors in the pre period are a matrix X0 with shape (T_pre, J). The
treated unit is a vector x1 with shape (T_pre,).

    w = argmin_w ||x1 - X0 w||^2
    subject to w >= 0 and sum_j w_j = 1

The post-period gap is y1_post - Y0_post w.
"""

import numpy as np
from scipy.optimize import minimize


# 1. Weights -----------------------------------------------------------------
def synthetic_weights(treated_pre, donors_pre):
    """Return non-negative weights that sum to 1.

    ``donors_pre`` has shape (T_pre, n_donors). ``treated_pre`` has shape (T_pre,).
    """
    donors_pre = np.asarray(donors_pre, dtype=float)
    treated_pre = np.asarray(treated_pre, dtype=float).reshape(-1)
    n_donors = donors_pre.shape[1]

    def loss(weights):
        gap = donors_pre @ weights - treated_pre
        return float(np.dot(gap, gap))

    start = np.full(n_donors, 1.0 / n_donors)
    result = minimize(
        loss,
        start,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n_donors,
        constraints={"type": "eq", "fun": lambda weights: np.sum(weights) - 1.0},
        tol=1e-12,
    )
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def synthetic_gap(treated, donors, n_pre):
    """Fit on the first ``n_pre`` rows and return the post-period gap."""
    weights = synthetic_weights(treated[:n_pre], donors[:n_pre])
    return treated[n_pre:] - donors[n_pre:] @ weights, weights


# 2. Demo --------------------------------------------------------------------
def _demo():
    donors = np.array([[0.0, 1.0], [1.0, 0.0], [1.0, 1.0], [2.0, 1.0]])
    treated = donors @ np.array([0.25, 0.75])
    print(np.round(synthetic_weights(treated[:2], donors[:2]), 3))


if __name__ == "__main__":
    _demo()
