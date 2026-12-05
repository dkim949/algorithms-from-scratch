# Causal methods

From-scratch estimators. Each notebook states when the contrast is identified and one common misuse. pytest compares the fits to a reference library or to a known effect.

| Topic | File | Status | Idea |
|---|---|---|---|
| Difference in differences | [difference_in_differences.py](difference_in_differences.py) | done | 2 by 2, two-way fixed effects, and an event study. Staggered TWFE is not one effect when exposure changes the effect. |
| Synthetic control | [synthetic_control.py](synthetic_control.py) | done | Non-negative weights that sum to 1, fit on the pre period. |
| Propensity scores | [propensity.py](propensity.py) | done | Inverse-probability weights and nearest-neighbor matching. |
| Instrumental variables | [instrumental_variables.py](instrumental_variables.py) | done | Two-stage least squares. |
| Regression discontinuity | [regression_discontinuity.py](regression_discontinuity.py) | done | Sharp local linear jump at a cutoff. |
| Double ML | [double_ml.py](double_ml.py) | done | Cross-fit AIPW and a partially linear residual slope. |
| Identification | [identification.md](identification.md) | note | Potential outcomes, and why a randomized experiment does not need a second design. |

Run pytest with the Python 3.11 test dependencies at the repository root. To run the DiD and RD notebook plots in the same environment, also install `matplotlib` and a Jupyter kernel. Synthetic control specifies the squared-error objective and simplex constraints directly and uses SciPy SLSQP to solve for the donor weights.
