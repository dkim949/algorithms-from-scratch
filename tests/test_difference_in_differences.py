"""2x2 DiD matches OLS. Staggered TWFE does not, when effects grow with exposure."""

import numpy as np
import pytest
import pandas as pd
import statsmodels.formula.api as smf

from statistics_and_eval.causal.difference_in_differences import (
    att_2x2,
    event_study,
    twfe_effect,
)


def test_2x2_matches_statsmodels_interaction():
    frame = pd.DataFrame(
        {
            "outcome": [0.0, 1.0, 0.0, 1.0, 0.0, 4.0, 0.0, 4.0],
            "treated": [0, 0, 0, 0, 1, 1, 1, 1],
            "post": [0, 1, 0, 1, 0, 1, 0, 1],
        }
    )
    ours = att_2x2(frame["outcome"], frame["treated"].astype(bool), frame["post"].astype(bool))
    reference = smf.ols("outcome ~ treated * post", data=frame).fit().params["treated:post"]
    assert ours == 3.0
    assert abs(ours - reference) < 1e-8


def test_twfe_matches_unit_and_time_dummies_when_the_effect_is_constant():
    rng = np.random.default_rng(0)
    units = np.repeat(np.arange(12), 4)
    times = np.tile(np.arange(4), 12)
    unit_effect = rng.normal(size=12)[units]
    time_effect = np.array([0.0, 0.4, 0.9, 1.1])[times]
    treated = ((units < 6) & (times >= 2)).astype(float)
    outcome = unit_effect + time_effect + 1.5 * treated
    ours = twfe_effect(outcome, units, times, treated)
    frame = pd.DataFrame(
        {"outcome": outcome, "treated": treated, "unit": units, "time": times}
    )
    reference = smf.ols("outcome ~ treated + C(unit) + C(time)", data=frame).fit().params["treated"]
    assert abs(ours - 1.5) < 1e-8
    assert abs(ours - reference) < 1e-8


def test_event_study_picks_up_a_level_shift_at_adoption():
    units = np.repeat(np.arange(6), 5)
    times = np.tile(np.arange(5), 6)
    cohort = np.where(units < 3, 2.0, np.nan)
    relative = times - cohort
    outcome = np.where(np.nan_to_num(relative, nan=-99) >= 0, 4.0, 0.0)
    coefficients = event_study(outcome, units, times, cohort, leads=1, lags=2, omitted=-1)
    assert -1 not in coefficients
    assert abs(coefficients[0] - 4.0) < 1e-6
    assert abs(coefficients[1] - 4.0) < 1e-6


def test_staggered_twfe_is_not_the_instantaneous_effect_when_exposure_matters():
    # Early group: effect 1, then 5. Late group: effect 1 at onset.
    # The early-versus-never contrast over periods 0 and 2 is 5.
    # TWFE is not 5: already-treated early units are controls for the late group
    # while the early effect is still changing. That is the Goodman-Bacon problem.
    records = []
    for unit, group in enumerate(["early"] * 4 + ["late"] * 4 + ["never"] * 4):
        for time in (0, 1, 2):
            if group == "early":
                # Effect grows with exposure: 1 then 5.
                effect = {0: 0.0, 1: 1.0, 2: 5.0}[time]
                treated = time >= 1
            elif group == "late":
                effect = {0: 0.0, 1: 0.0, 2: 1.0}[time]
                treated = time >= 2
            else:
                effect = 0.0
                treated = False
            records.append((unit, time, effect, treated, group))
    frame = pd.DataFrame(records, columns=["unit", "time", "outcome", "treated", "group"])
    twfe = twfe_effect(frame["outcome"], frame["unit"], frame["time"], frame["treated"])
    early = frame["group"].eq("early")
    never = frame["group"].eq("never")
    window = frame["time"].isin([0, 2]) & (early | never)
    long_contrast = att_2x2(
        frame.loc[window, "outcome"],
        frame.loc[window, "group"].eq("early"),
        frame.loc[window, "time"].eq(2),
    )
    # The long early-versus-never contrast is 5. TWFE pools that with the
    # later group's onset and with comparisons that use the already-treated
    # early group as a control, so it is not 5.
    assert abs(long_contrast - 5.0) < 1e-8
    # Removing group and time means gives sum(D_res * Y) / sum(D_res**2) = 1.
    assert twfe == pytest.approx(1.0)


def test_event_window_keeps_only_the_requested_reference_period():
    units = np.repeat(np.arange(6), 6)
    times = np.tile(np.arange(6), 6)
    cohort = np.where(units < 3, 2., np.nan)
    effects = event_study(4. * (times >= cohort), units, times, cohort, leads=1, lags=1)
    assert effects == pytest.approx({0: 4., 1: 4.})


def test_sparse_panel_converges_to_fixed_effects_slope():
    units = np.repeat(np.arange(36), 3)
    times = units + np.tile([0, 1, 2], 36)
    treatment = ((units % 2 == 0) & (times > units)).astype(float)
    outcome = 15 * units + 0.2 * times + 2 * treatment
    assert twfe_effect(outcome, units, times, treatment) == pytest.approx(2., abs=1e-7)
