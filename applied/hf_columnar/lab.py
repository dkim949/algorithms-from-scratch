"""Check and time two penguin queries on a temporary local Parquet file."""

import argparse
import math
import multiprocessing
import os
import platform
import resource
import sys
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from numbers import Integral, Real
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import pyarrow as pa
import pyarrow.parquet as pq

from queries import COLUMNS, ENGINES, THRESHOLD, Row


# 1. Known inputs and answers. A row is (key, rows, valid masses, mean grams).
def _fixture(path: Path, copies: int) -> None:
    observations = [
        ("Adelie", None), ("Adelie", 3000.0), ("Adelie", 3500.0),
        ("Chinstrap", 4000.0), ("Gentoo", 5000.0), ("Gentoo", 5500.0),
        (None, 5700.0), ("Gentoo", 6000.0),
    ]
    table = pa.table(
        {
            "species": [s for s, _ in observations for _ in range(copies)],
            "body_mass_g": [g for _, g in observations for _ in range(copies)],
            "observation_id": range(len(observations) * copies),
        }
    )
    pq.write_table(table, path, row_group_size=2 * copies)


def _answers(hf: bool, copies: int) -> dict[str, list[Row]]:
    if hf:
        # Sums from the source CSV. Each Gentoo contributes to both reports.
        return {
            "scan": [("Gentoo", 33, 33, 188600 / 33)],
            "join": [
                ("panel", 276, 274, (558800 + 624350) / 274),
                ("extra", 124, 123, 624350 / 123),
                (None, 68, 68, 253850 / 68),
            ],
        }
    return {
        "scan": [("Gentoo", 2 * copies, 2 * copies, 5750.0), (None, copies, copies, 5700.0)],
        "join": [
            ("panel", 6 * copies, 5 * copies, 4600.0),
            ("extra", 3 * copies, 3 * copies, 5500.0),
            (None, 2 * copies, 2 * copies, 4850.0),
        ],
    }


def _inspect(path: Path, expected_rows: int) -> None:
    import pandas as pd

    file = pq.ParquetFile(path)
    schema = file.schema_arrow
    print(f"{file.metadata.num_rows:,} rows, {path.stat().st_size:,} bytes")
    print(schema.remove_metadata())
    table = file.read(columns=COLUMNS)
    expected = pa.schema([("species", pa.string()), ("body_mass_g", pa.float64())])
    if len(table) != expected_rows or not table.schema.equals(expected):
        raise ValueError("Unexpected row count or projected schema")
    mass = schema.get_field_index("body_mass_g")
    maxima = []
    for i in range(file.num_row_groups):
        stats = file.metadata.row_group(i).column(mass).statistics
        maxima.append(stats.max if stats and stats.has_min_max else None)
    print(f"Mass maxima by row group: {maxima}. Keep mass >= {THRESHOLD:g} g.")
    frame = table.to_pandas(types_mapper=pd.ArrowDtype)
    restored = pa.Table.from_pandas(frame, preserve_index=False)
    if not table.equals(restored):
        raise AssertionError("Arrow → pandas → Arrow changed types, order, nulls or values")
    print(f"Round trip OK: {frame.dtypes.to_dict()}, nulls={frame.isna().sum().to_dict()}")


# 2. A sorted list preserves duplicate groups that a dict could hide.
def _check(actual: list[Row], expected: list[Row]) -> None:
    def order(row: Row) -> tuple[bool, str]:
        return row[0] is None, row[0] or ""

    for got, want in zip(sorted(actual, key=order), sorted(expected, key=order), strict=True):
        counts_ok = all(isinstance(v, Integral) and not isinstance(v, bool) for v in got[1:3])
        avg = got[3]
        mean_ok = avg is None if want[3] is None else (
            isinstance(avg, Real) and not isinstance(avg, Integral)
            and math.isclose(avg, want[3], rel_tol=1e-12, abs_tol=1e-9)
        )
        if not counts_ok or got[:3] != want[:3] or not mean_ok:
            raise AssertionError(f"Expected {want}, got {got}")


# 3. Import, connect and prepare memory inputs before starting the timer.
def _run(
    name: str, case: str, path: Path, expected: list[Row], repeats: int, plans: bool
) -> tuple[list[float], float]:
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    query = ENGINES[name](path, case == "scan", plans)
    times = []
    for _ in range(1 + repeats):
        start = perf_counter_ns()
        rows = query()
        times.append((perf_counter_ns() - start) / 1e6)
        _check(rows, expected)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return times, peak / (1024 ** 2 if sys.platform == "darwin" else 1024)


def _benchmark(path: Path, answers: dict[str, list[Row]], repeats: int) -> None:
    print(platform.platform(), platform.machine(), f"{os.cpu_count()} logical CPUs")
    print("Python", platform.python_version(), *(f"{k}={version(k)}" for k in [*ENGINES, "numpy"]))
    print(f"Threads requested: 1 per pool. First call + {repeats} warm calls. Local OS cache primed.")
    print("case  tool      first ms  warm median ms  warm min..max ms   peak RSS MiB")
    for case, expected in answers.items():
        for name in ENGINES:
            # One clean process per pair. Its lifetime RSS includes imports and setup.
            with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
                times, rss = pool.submit(_run, name, case, path, expected, repeats, False).result()
            warm = times[1:]
            print(f"{case:5} {name:8} {times[0]:9.3f} {median(warm):15.3f} "
                  f"{min(warm):9.3f}..{max(warm):7.3f} {rss:12.1f}")


def main() -> None:
    """Run the offline lesson unless the learner explicitly requests the Hub."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf", action="store_true", help="fetch the pinned public train split")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plans", action="store_true", help="show Polars and DuckDB scan plans")
    mode.add_argument("--bench", action="store_true", help="time checked queries in new processes")
    parser.add_argument("--repeats", type=int, default=5, help="warm calls per benchmark")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    for variable in ("POLARS_MAX_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"

    copies = 1024 if args.bench and not args.hf else 1
    with TemporaryDirectory(dir=Path(__file__).parent) as tmp:
        path = Path(tmp) / "birds.parquet"
        if args.hf:
            from hub import fetch

            path.write_bytes(fetch())
        else:
            print(f"Offline synthetic fixture (multiplicity {copies})")
            _fixture(path, copies)
        _inspect(path, 344 if args.hf else 8 * copies)
        answers = _answers(args.hf, copies)
        for case, expected in answers.items():
            print(f"Expected {case} (key, rows, valid, mean g): {expected}")
        if args.bench:
            _benchmark(path, answers, args.repeats)
        else:
            for name in ENGINES:
                for case, expected in answers.items():
                    _run(name, case, path, expected, 0, args.plans)
                print(f"{name}: scan and join OK")


if __name__ == "__main__":
    main()
