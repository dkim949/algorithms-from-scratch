# Kaggle Atlas

**Which revision could a dispatcher actually see?** A correction recorded at minute 28 and published at 31 cannot support a decision at 30. On 40 synthetic orders, checking the publication time reduced invalid approvals from 7 of 20 to 0 of 20. The example below also checks that the original revision still works at minute 30.

The [register](register.csv) is an inventory of **39 records**, including holds and one exclusion. Ten have a ranked plan. The first three have pilot designs. Only the verifier pilot runs here. There are **zero official submissions**. All executable examples use synthetic inputs and print to the terminal.

## Run from the repository root

Start with Node alone. The second command prints each decision, visible revision, reason and unsafe flag for both rules.

```sh
node applied/kaggle-atlas/replay.mjs
node applied/kaggle-atlas/replay.mjs --details
node --test applied/kaggle-atlas/replay.test.mjs
```

Python 3.11 runs the inventory checks and paired Fourier experiment with its standard library. R4 and full Python test discovery also need NumPy. Use an environment with NumPy installed. To reproduce the tested version in a fresh local environment, run `python3.11 -m venv .venv`, activate it with `source .venv/bin/activate` and run `python3.11 -m pip install numpy==2.4.6`.

```sh
python3.11 -B applied/kaggle-atlas/test_register.py
python3.11 -B applied/kaggle-atlas/fourier.py
python3.11 -B applied/kaggle-atlas/round4.py
python3.11 -B -m unittest discover -s applied/kaggle-atlas -v
```

**Test evidence.** Both replay modes, the Python scripts and the project tests ran with Node 25.6.1, Python 3.11.14 and a cached NumPy 2.4.6 package. Eight Node tests and eight Python tests passed, including the two register checks. The Fourier `FAIL` lines are the expected negative result. Run these tests explicitly. The root pytest configuration discovers only the top-level tests directory.

## Plan and acceptance checks

1. **Audit the inventory.** Preserve stable IDs, source links, year and priority. Check 39 unique IDs, ten ranks, two original designs and the 23 competition data/rules link pairs. Keep earlier observations separate from code run here.
2. **Replay the failures.** Match the R4 and R5 reference values at the precision below. Reproduce the legacy gate's four invalid approvals and the paired Fourier transfer failure. Preserve deliberately wrong controls so a change that hides a failure is visible.
3. **Repair one pilot.** A timestamp guard alone cannot choose the right revision. Freeze one proposal per order, then compare event time alone against an as-of rule. Require the expected action and visible revision for every order, no accepted future evidence and unchanged results after reordering records. Check ties, malformed values and the exact release boundary separately.

### Verifier pilot

[The 40 timelines](timelines.mjs) have hand-written labels prepared separately from [the decision rule](verifier.mjs). [The tests](replay.test.mjs) pin the SHA-256 of their JSON representation. Twenty proposals are valid. The other twenty include four each with a wrong identity, stale revision, future revision, invalid clock or unsupported action. The scorer removes labels before invoking either rule.

- Clocks are nonnegative whole minutes. For the requested order, retain positive integer revisions with `event <= available <= cutoff`. Exclude invalid clocks before selecting the highest revision number. Reject a tie at the top. A late release of an older version cannot supersede a newer one.
- Require the proposal to cite that order and revision. Read the bounds from the visible record. For finite ordered bounds, choose `review` if the lower bound exceeds 40, `no_alert` if the upper bound is at most 40, and `verify` otherwise. Two explicit nulls also call for verification. A partial or malformed interval cannot justify a decision.
- Accept only the supported action. A valid request for more evidence counts as `verify`. Refusing a proposal counts as `reject`. The control ignores the availability field entirely.

| Rule | Invalid accepted | Future accepted | Unjustified no_alert | Correct review or no_alert | Correct verify | Unnecessary reviews |
|---|---:|---:|---:|---:|---:|---:|
| Event time only | 7/20 | 4/4 | 5 | 11/14 | 5/6 | 1 |
| As of cutoff | 0/20 | 0/4 | 0 | 14/14 | 6/6 | 0 |

The eight `delayed-` cases test both directions. Event time alone accepts four premature corrections and rejects four still-valid decisions. It also accepts three proposals with malformed publication times. These counts overlap with the no-alert column. At assumed costs of 1, 5 or 20 review units per invalid approval, the totals are 7, 35 or 140 versus zero. No minutes or monetary savings were measured.

These are deliberately adverse examples under a known rule. They provide regression coverage only. There is no independent field sample, operational error rate or evidence of demand for a model.

## Replayed controls

### Forecasting and the legacy gate

Both seeded runs use eight series, 90 training days and one 30-day forecast. MAE averages absolute errors across all 240 test values. The week mean stays flat. The repeat cycles through days 83–89, indexed from zero.

| Synthetic run | Week mean | Week repeat | Trend with weekday adjustment |
|---|---:|---:|---:|
| [R4](round4.py) | 4.0867 | 3.4592 | 1.7195 |
| [R5 stable](r5.mjs) | 4.180 | 3.670 | 1.891 |
| R5 reversal from day 90 | 5.111 | 4.325 | 6.420 |

R4 adds centered raw weekday means. Its last-value MAE was 7.2421. The deliberately leaked future mean scored 3.4297 and is excluded. R5 uses detrended weekday residuals. The trend rule loses to repetition after reversal. Its two regimes continue one random stream, so the gap also reflects different noise draws.

R4 telemetry uses a 99th percentile absolute channel threshold of 4.6771 from 350 training steps. The 150 test steps include 16 positive timestamps in two runs. Point F1 was 0.6087 versus 0.1895 for random guesses. Refitting on all steps leaked test information yet gave the same 0.6087. Equal F1 cannot certify a clean split or measure episode detection.

The original R5 gate hard-codes an order and revision. It matches 12/12 labels (five accepts and seven rejections) while accepting all four extra invalid times (`null`, `NaN`, `"unknown"`, `undefined`). The repair rejects those values in each clock field. The 40-order comparison uses a separate event-only control because the original gate cannot represent multiple releases.

### Paired Fourier control

[Fourier](fourier.py) reuses seed 20261212 for each condition, with 200 examples per class and 64 samples per signal. The classifier reads bins 3 and 8. The nuisance rule reads bins 11 and 15. Reference balanced accuracy (BA) was 1.0000 against 0.9200 for nuisance at agreement 0.92 and noise SD 1.

| Nuisance agreement 0.08 | Original bins | Signal moved to 5 and 6 | Nuisance BA |
|---|---:|---:|---:|
| Noise SD 1 | 1.0000 | 0.5100 | 0.0725 |
| Noise SD 2 | 0.9500 | 0.5100 | 0.1100 |

Moving the signal alone breaks the rule. Both moved conditions beat nuisance but fail the BA floor of 0.70 and the maximum drop of 0.15 from the reference. The WOODS generator, environments and training protocol differ and remain unrun.

## Inventory on 12 December 2026

The snapshot includes 35 external records from 2022–26, two original designs, one continuing 2021 practice task and a 2019 exclusion. Year refers to a release or event, which may differ from observation dates. This manually selected sample cannot estimate competition prevalence. Blank ranks mean no ranked start.

| Rank | ID | Evidence available | Next bounded question |
|---:|---|---|---|
| 1 | supply | Earlier four-week smoke | Can a weekday rule survive a one-day publication delay? |
| 2 | modena | Earlier duration smoke | Are creation batches and label maturity compatible with ETA analysis? |
| 3 | evidence | Synthetic pilot here | Can an unpublished correction change an earlier decision? |
| 4 | slots | Workbooks inspected | Can slot changes reduce overflow at fixed capacity? |
| 5 | demand | Earlier lag smoke | Which fields construct the target? |
| 6 | merl | Archive schema inspected | Can a feasible schedule avoid the solution workbook? |
| 7 | coupon | Original simulation plan | What policy meets a fixed budget under known outcomes? |
| 8 | tsp | Instance listing | Does a directed route improve while remaining feasible? |
| 9 | anchor | Workbook and cleaning logic inspected | Why do 375 subject numbers correspond to 368 reported people? |
| 10 | nomiracl | Release tree | Can a dev-only rule beat always abstaining without label hints? |

The [CSV](register.csv) gives a public source, eligibility snapshot, evidence, rights caveat and next action for each ID. The `mode` field distinguishes external tasks, adaptations, original designs and one planned faithful replay. The `repro` field describes what was actually checked. Among the ten ranked rows, three have earlier smoke scores, three had file inspections, two reached metadata only, one is a plan and one has a runnable fixture. The other 29 rows break down as follows.

| Status | IDs | Limit |
|---|---|---|
| source_only | congestion, books, september, decimeter, aial, mini, merch, finagent, buildings, fraud, attrition | Page, task or rules identified. No replay. |
| metadata | destination, cars, routes, road, finder | Listing or data label only. |
| blocked | enefit, porter, rohlik, multisite, finance, stickers, traffic, mobility, store | Acquisition or rights unresolved. |
| partial | esa, arc | Public components identified. Hidden evaluation unavailable. |
| plan | woods | Faithful reproduction proposed. |
| excluded | dataco | Original outside the window. Separate invitation-only event. |

Rohlik order counts and product sales have different targets. FinDER overlaps FinanceRAG. The verifier and coupon rows link to inspirations only. The R4, R5 and Fourier controls add no inventory rows.

### Historical evidence and rights

The following numbers come from earlier checks. **No real input was downloaded or rerun here.** The project contains no acquisition code or raw files.

- **SupplyGraph** by Wasi, Islam and Akib. Four explored weeks across 41 series gave pooled MAE 584.05 for the last day, 352.13 for the previous weekday and 309.50 for the four-week median. The median was added after inspection and lost one week. All 1,148 cells are development evidence. No graph comparison or delay experiment ran. The [HF release](https://huggingface.co/datasets/azminetoushikwasi/SupplyGraph) card listed MIT, the Kaggle v2 mirror CC BY-NC 4.0 and the source repository LGPL-2.1. Keep use private and noncommercial pending reconciliation. The register pins the unit sales file at revision `fc1b8e2d22ba5c0fb5db607a77dd823749c07284`, SHA-256 `f1d2c9a7ea239e601d5945f477bba7b7aff098a3173360182640287eb7518eba`. A future permitted replay must check the digest and 221 consecutive daily dates before scoring.
- **Modena** by Masola. Two overlapping tails on 567 orders gave duration MAE 161.77 and 210.36 minutes. Each cutoff excluded eight still-open earlier orders. The creation clock and final-day completeness remain unresolved. Future work must use **only UTC creation and delivery timestamps**, train only on deliveries strictly before cutoff and keep aggregates only. Never persist raw rows, personal fields, identifiers or GPS.
- **Synthetic product demand.** Earlier lag-1 and lag-7 MAE were 16,209.67 and 15,853.58 on 137 shared product-day keys. Duplicates and target construction remain unresolved. Slots, MERL and the service-level study had structural inspections only.
- **Other historical claims.** Discovery counts, third-party recipes, an earlier eight-case verifier claim, retrieval and abstention scores, older unpaired waveform results and proposed agent comparisons have no runnable reproduction here. No hidden tests, model services or benchmark submissions were used.

The 23 competition rows retain data and rules links. Eligibility describes the source snapshot, never individual permission. A page response can be an application shell. A 401 or 404 describes one request. The earlier scheduled and ongoing labels require fresh checks before entry. The register tests validate structure and public URL patterns offline. They do not establish current reachability, terms or redistribution rights. Check each release, attribution obligations and competition rules separately. Repository licensing does not extend to linked datasets.
