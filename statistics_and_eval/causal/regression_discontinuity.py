"""Sharp regression discontinuity with local linear regression.

Idea
----
Units just to the left of a cutoff and units just to the right are compared.
A line is fit on each side, inside a bandwidth, with more weight near the
cutoff. The jump between the two lines at the cutoff is the effect.

Math
----
Let x be the running variable minus the cutoff, D = 1{running >= cutoff},
and h the bandwidth. On |x| <= h, with triangular weights (1 - |x| / h):

    y = a + b x + tau D + c D x + error

tau is the effect. Rows outside the bandwidth are not used.
"""

import numpy as np


# 1. Estimator ---------------------------------------------------------------
def sharp_local_linear(outcome, running, cutoff, bandwidth):
    """Return the jump at ``cutoff`` from a triangular local linear fit."""
    outcome = np.asarray(outcome, dtype=float).reshape(-1)
    running = np.asarray(running, dtype=float).reshape(-1)
    if not np.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("Bandwidth must be positive and finite.")
    centered = running - cutoff
    window = np.abs(centered) <= bandwidth
    if np.sum(window) < 4:
        raise ValueError("The bandwidth contains too few rows to fit two lines.")
    side = centered[window]
    treated = (running[window] >= cutoff).astype(float)
    # Step 1: design is 1, x, D, D*x inside the window.
    design = np.c_[np.ones(side.shape[0]), side, treated, treated * side]
    # Step 2: triangular kernel, K(u) = (1 - |u|)_+ with u = x / h.
    weights = np.clip(1.0 - np.abs(side) / bandwidth, 0.0, None)
    scale = np.sqrt(weights)
    coefficients, _, rank, _ = np.linalg.lstsq(design * scale[:, None], outcome[window] * scale, rcond=None)
    if rank < 4:
        raise ValueError("Each side needs two distinct running values with positive weight.")
    return float(coefficients[2])


# 2. Demo --------------------------------------------------------------------
def _demo():
    rng = np.random.default_rng(0)
    running = rng.uniform(-1, 1, 500)
    outcome = 0.2 + running + 1.5 * (running >= 0)
    print(round(sharp_local_linear(outcome, running, cutoff=0.0, bandwidth=0.8), 3))


if __name__ == "__main__":
    _demo()
