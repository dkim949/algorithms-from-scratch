# Identification

A flexible fit is not a causal estimate. These two ideas have no estimator of their own in this folder. Parallel trends are in the difference-in-differences notebook. The instrument condition is in the instrumental-variables notebook.

| Idea | Status | Note |
|---|---|---|
| Potential outcomes | note | A row shows Y(1) or Y(0), not both. The missing one is the counterfactual. The effect for a unit is Y(1) - Y(0). |
| Randomized experiment | note | Random assignment makes the treated and untreated groups exchangeable, so a difference in means estimates the average effect. Do not add difference-in-differences or matching on top of a design that was already randomized. |
