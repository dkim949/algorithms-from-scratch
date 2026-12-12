# A Hugging Face dataset through four Python tools

How many penguins weigh at least 5,500 g? Why can a report about 344 birds have 468 rows? Start with eight invented observations, then ask the same questions of a public Hugging Face (HF) split.

## Start offline

From the repository root on macOS or Linux, use Python 3.11 and a CPU. Installation needs wheels from PyPI or a local cache. The default lesson needs no network.

```sh
cd applied/hf_columnar
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --only-binary=:all: -r requirements.in
python lab.py
```

Stay in this folder for the remaining commands. [requirements.in](requirements.in) pins the lab separately from the original notebooks. [lab.py](lab.py) creates one temporary file per run and removes it on exit.

## Plan and acceptance criteria

1. Inspect the schema and project two columns. An Arrow → pandas → Arrow round trip must preserve field types, row order, nulls and values.
2. Run a selective scan and a reporting join in all four tools. Match the answers below for every group, including missing keys and repeated matches.
3. Opt in to the Hub experiment. Verify both revisions, the data license, split, byte count and checksum before reading the Parquet file. Run the same checks on all 344 rows.
4. Benchmark both cases. Check every materialized answer, separate first and warm calls, and report process memory outside the timer.

Run `python -m unittest -v test_lab` for the [offline tests](test_lab.py), including an empty scan, groups with no valid masses and rejected downloads.

## 1. Predict what the reader can skip

Run `python lab.py --plans`. Look at the mass maxima before reading the plans. Which two row groups can a reader exclude using only statistics?

The fixture is ordered by mass with the missing value first. The maxima are 3,000, 4,000, 5,500 and 6,000 g. The first two groups cannot qualify. The third stays because the boundary is inclusive. A null mass fails the predicate. Project just `species` and `body_mass_g`, then group the qualifying rows by species.

In [queries.py](queries.py), compare how the four implementations ask for that work.

| Tool | What to look for |
|---|---|
| pandas | [read_parquet](https://pandas.pydata.org/docs/reference/api/pandas.read_parquet.html) passes columns and filters to PyArrow. pandas groups the resulting frame. This route shares a reader with PyArrow. |
| Polars | Lazy expressions let the optimizer [push filters and projections down](https://docs.pola.rs/user-guide/lazy/optimizations/). Find `PROJECT 2/3 COLUMNS` and `SELECTION`. We request [streaming](https://docs.pola.rs/user-guide/concepts/streaming/) for the scan. Some operations can fall back to in-memory execution. |
| PyArrow | The [Dataset scanner](https://arrow.apache.org/docs/23.0/python/dataset.html) selects columns and applies an expression. We materialize a table and use [grouped compute](https://arrow.apache.org/docs/python/compute.html#grouped-aggregations). Arrow supplies columnar storage, interchange and compute. It has no general SQL interface here. |
| DuckDB | Find the projections and filter inside `READ_PARQUET` in the SQL plan. [Parquet pushdown](https://duckdb.org/docs/stable/data/parquet/overview) can exclude whole row groups when statistics permit it. |

A plan shows where the filter runs. Measuring physical bytes read would require separate instrumentation.

## 2. Explain the extra rows

The in-memory query starts from **all** observations. A small, invented lookup sends Adelie to `panel` and Gentoo to both `panel` and `extra`. A left join keeps unmatched birds under a null report. The lookup has no null species, so the join does not depend on how a tool matches two null keys.

Predict what would change if you deduplicated the lookup by species. Each of the three synthetic Gentoo birds contributes twice. The join produces 8 + 3 = 11 rows. Counting a row and counting a valid mass answer different questions.

| Offline case | Group | Rows | Valid masses | Mean g |
|---|---|---:|---:|---:|
| Scan | Gentoo | 2 | 2 | 5,750 |
| Scan | null species | 1 | 1 | 5,700 |
| Join | panel | 6 | 5 | 4,600 |
| Join | extra | 3 | 3 | 5,500 |
| Join | null report | 2 | 2 | 4,850 |

Check `panel` by hand. The valid masses sum to 23,000 g. The sixth bird has no recorded mass. Divide by five. In pandas, [dropna=False](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.groupby.html) keeps the missing group key.

The checker compares sorted rows, rejects missing or duplicate groups, and requires exact string/null keys and integer counts. Integer widths may differ. Means must be floating point within relative tolerance `1e-12` or absolute tolerance `1e-9` g. An all-missing group must have a null mean.

**Interchange exercise.** Find `types_mapper=pd.ArrowDtype` in `_inspect`. Compare the printed null counts with the fixture. The [pandas conversion](https://arrow.apache.org/docs/python/pandas.html) uses nullable Arrow-backed columns and omits the generated index on return. Equality here checks data and types, without assuming zero copies or identical metadata.

## 3. Follow a split from the Hub to Parquet

```sh
python lab.py --hf --plans
```

This is the network opt-in. [hub.py](hub.py) uses anonymous HTTPS and parses JSON and verified Parquet only. No account, token, model, remote code or paid service is involved. Each run downloads the file anew. If a check fails, the command stops. Omit `--hf` to run the synthetic lesson.

1. Read the [dataset card](https://huggingface.co/datasets/SIH/palmer-penguins) and compare its license with the [original Palmer Penguins project](https://allisonhorst.github.io/palmerpenguins/#license) by Horst, Hill and Gorman. The data are [CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/). The source repository contains a CSV.
2. Compare the two [Hub API](https://huggingface.co/docs/hub/api) responses below. The card supplies the license. The separate [Viewer conversion](https://huggingface.co/docs/dataset-viewer/parquet) supplies the Parquet file. In `default/train/0000.parquet`, the components identify configuration, split and shard. Check the single shard's size and LFS SHA-256 against the pins, then hash the downloaded bytes.
3. Inspect the eight fields and the two missing masses. Find `PROJECT 2/8 COLUMNS`. The real file has **one** row group with maximum 6,300 g. The same filter now excludes no whole group.

| Verified 2026-12-12 | Immutable pin |
|---|---|
| [Source metadata](https://huggingface.co/api/datasets/SIH/palmer-penguins/revision/e13dbb8b1feeec1416b0a3d949e2fa38ab74975a?blobs=true) · 2024-03-05 UTC | `e13dbb8b1feeec1416b0a3d949e2fa38ab74975a` |
| [Conversion metadata](https://huggingface.co/api/datasets/SIH/palmer-penguins/revision/20bd3089d23e645f4b09b06e6dba2e55d8dabd50?blobs=true) · 2024-03-05 UTC | `20bd3089d23e645f4b09b06e6dba2e55d8dabd50` |
| Train shard · 7,323 bytes | `b89006555839f7b47e8045e57104aafafa1f84330012c8d380df01ff0a665b6e` |

Each metadata read is capped at 32 KiB. The data read allows one extra byte to detect overflow. Only the exact pinned length and digest pass. No dataset is bundled.

**Check against the source CSV.** The scan returns 33 Gentoo birds totaling 188,600 g. The join produces 468 rows because all 124 Gentoo birds match twice. The three groups have 276/274, 124/123 and 68/68 rows/valid masses for `panel`, `extra` and null respectively. See `_answers` for the corresponding sums and means.

## 4. Measure two workflows

```sh
python lab.py --bench --repeats 5
python lab.py --hf --bench --repeats 5
```

- **Scan, local end to end.** Each call opens the same file, projects, filters, groups and returns Python tuples. Download, file creation, imports, connection setup and validation are outside the timer.
- **Join, in memory.** Read the two unfiltered columns and build the lookup once per worker. Use eager frames in pandas and Polars, Arrow tables in PyArrow and registered Arrow tables in DuckDB. Time the left join, grouping and tuple conversion. The two cases ask different questions. Subtracting their times cannot isolate I/O.
- **First and warm.** Use a fresh process for each tool and case in the table order below. Inspection has already read the projected columns. The first query has a fresh runtime with a primed OS file cache. Keep that value separate from the warm median and range, following [pyperf's warmup guidance](https://pyperf.readthedocs.io/en/latest/run_benchmark.html). No cache flush or physical cold-disk measurement. Run on an idle machine and repeat the whole command to check variability.
- **Resources.** Request one thread per Polars, Arrow CPU/I/O, DuckDB and common math pool. Multiple pools can coexist. Read [peak RSS](https://docs.python.org/3/library/resource.html#resource.getrusage) after the loop. It includes the interpreter, shared imports, input preparation and results. It cannot isolate the query's allocation.

### One smoke run

Measured 2026-12-12 on Apple M2 Max, 12 logical CPUs, 32 GiB, macOS 26.2 arm64, Python 3.11.14. [pandas 2.3.3](https://pypi.org/project/pandas/2.3.3/), [Polars 1.36.1](https://pypi.org/project/polars/1.36.1/), [PyArrow 23.0.1](https://pypi.org/project/pyarrow/23.0.1/), [DuckDB 1.4.4](https://pypi.org/project/duckdb/1.4.4/) and [NumPy 2.3.5](https://pypi.org/project/numpy/2.3.5/). Five warm calls after one first call per case.

Synthetic repeats each observation 1,024 times (8,192 rows, 47,160 bytes). HF uses the original 344 rows (7,323 bytes). Each cell gives **scan / join** in that order. The CLI also prints first calls and warm ranges.

| Tool | Synthetic median ms | HF median ms | Synthetic peak MiB | HF peak MiB |
|---|---:|---:|---:|---:|
| pandas | 1.454 / 2.227 | 1.160 / 1.079 | 105.4 / 107.9 | 104.4 / 105.8 |
| Polars | 0.486 / 0.477 | 0.423 / 0.137 | 130.8 / 130.5 | 130.5 / 129.2 |
| PyArrow | 0.624 / 0.563 | 0.509 / 0.189 | 104.5 / 105.1 | 105.0 / 104.8 |
| DuckDB | 0.299 / 1.134 | 0.248 / 0.595 | 121.4 / 127.2 | 121.4 / 126.4 |

Both inputs are tiny. Fixed call overhead, repeated values, process startup effects and execution order limit what these numbers can tell us. They establish that both workflows ran and returned checked answers.

## Which tool would you keep?

- **Keep pandas** for a small table already in a notebook when the next step needs its index, plotting or pandas APIs. Here a quick inspection of the two missing masses needs only the existing frame.
- **Use Polars** when you want a chain of expressions from scan to aggregation and can inspect the optimized plan. Check the operations that support streaming before counting on a memory bound.
- **Use PyArrow** for explicit schema control, selective batches or moving a table between libraries. The teaching scanner materializes its filtered output. Iterate batches instead when the consumer can process them incrementally.
- **Try DuckDB** when a local question is naturally a SQL join across files and tables. Its appeal is in-process SQL, direct Parquet scans, pushdown and [queries over Arrow](https://duckdb.org/docs/stable/guides/python/sql_on_arrow.html) without running a database service. Keep the Arrow input, join and aggregate in DuckDB, then take the small result into pandas for plotting.

**Migration decision.** Keep a working workflow until representative files, join cardinalities, conversion costs and memory limits justify a change. These measurements establish neither an adoption trend nor a general speed ranking.
