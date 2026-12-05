"""Difference-in-differences, two-way fixed effects, and an event study.

Idea
----
A 2 by 2 difference-in-differences subtracts the comparison group's change
from the treated group's change. Two-way fixed effects is the same idea on a
panel: unit means and time means are removed, then the treated indicator is
regressed on what is left. An event study replaces that single indicator
with a dummy for each period relative to adoption.

Math
----
2 by 2:

    ATT = (ybar_treat,post - ybar_treat,pre) - (ybar_control,post - ybar_control,pre)

Two-way demeaning, iterated until unit and time means of the residual are
zero:

    tau = (D_resid · y_resid) / (D_resid · D_resid)

Staggered adoption with effects that grow in exposure does not make that
tau equal to the effect in any one 2 by 2. Already-treated units become
controls for later groups, and a changing effect gets a negative weight.
That is the Goodman-Bacon problem. It is demonstrated in the tests, not
assumed away.
"""

import numpy as np


# 1. 2 by 2 ------------------------------------------------------------------
def _mean(values, mask):
    if not np.any(mask):
        raise ValueError("A 2 by 2 cell is empty.")
    return float(np.mean(values[mask]))


def att_2x2(outcome, treated, post):
    """Return the 2 by 2 ATT. ``treated`` and ``post`` are boolean."""
    outcome = np.asarray(outcome, dtype=float).reshape(-1)
    treated = np.asarray(treated, dtype=bool).reshape(-1)
    post = np.asarray(post, dtype=bool).reshape(-1)
    treated_change = _mean(outcome, treated & post) - _mean(outcome, treated & ~post)
    comparison_change = _mean(outcome, ~treated & post) - _mean(outcome, ~treated & ~post)
    return treated_change - comparison_change


# 2. Two-way fixed effects ---------------------------------------------------
def twoway_demean(values, unit, time):
    """Residual after unit and time means. Iterated, so unbalanced panels work."""
    residual = np.asarray(values, dtype=float).reshape(-1).copy()
    unit = np.asarray(unit)
    time = np.asarray(time)
    for _ in range(50):
        previous = residual.copy()
        for label in np.unique(unit):
            mask = unit == label
            residual[mask] -= residual[mask].mean()
        for label in np.unique(time):
            mask = time == label
            residual[mask] -= residual[mask].mean()
        if np.max(np.abs(residual - previous)) < 1e-12:
            break
    return residual


def twfe_effect(outcome, unit, time, treated):
    """Coefficient on ``treated`` after unit and time fixed effects."""
    treated_residual = twoway_demean(np.asarray(treated, dtype=float), unit, time)
    outcome_residual = twoway_demean(outcome, unit, time)
    denominator = float(np.dot(treated_residual, treated_residual))
    if denominator == 0.0:
        raise ValueError("Treatment has no within-unit-and-time variation.")
    return float(np.dot(treated_residual, outcome_residual) / denominator)


# 3. Event study -------------------------------------------------------------
def event_study(outcome, unit, time, cohort, leads=2, lags=2, omitted=-1):
    """Coefficients on time relative to each unit's first treated period.

    ``cohort`` is that first period, or NaN when the unit is never treated.
    The omitted relative time is the reference (default -1).
    """
    outcome = np.asarray(outcome, dtype=float).reshape(-1)
    unit = np.asarray(unit)
    time = np.asarray(time, dtype=float)
    cohort = np.asarray(cohort, dtype=float)
    relative = time - cohort
    horizons = [h for h in range(-leads, lags + 1) if h != omitted]
    columns = [(np.nan_to_num(relative, nan=1e18) == h).astype(float) for h in horizons]
    design = np.column_stack(columns)
    demeaned = np.column_stack(
        [twoway_demean(design[:, j], unit, time) for j in range(design.shape[1])]
    )
    outcome_residual = twoway_demean(outcome, unit, time)
    coefficients, *_ = np.linalg.lstsq(demeaned, outcome_residual, rcond=None)
    return {horizon: float(value) for horizon, value in zip(horizons, coefficients)}


# 4. Demo --------------------------------------------------------------------
def _demo():
    outcome = np.array([0.0, 0.0, 1.0, 4.0])
    treated = np.array([False, False, True, True])
    post = np.array([False, True, False, True])
    print("2x2 ATT", att_2x2(outcome, treated, post))


if __name__ == "__main__":
    _demo()
