"""Two queries, four implementations. Mean mass = sum(valid grams) / valid count."""

from collections.abc import Callable
from pathlib import Path

import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

COLUMNS = ["species", "body_mass_g"]
THRESHOLD = 5500.0
# A penguin can appear in both reports. Keep unmatched birds in a null group.
REPORTS = {"species": ["Adelie", "Gentoo", "Gentoo"], "report": ["panel", "panel", "extra"]}

Row = tuple[str | None, int, int, float | None]
Query = Callable[[], list[Row]]


# 1. Each factory sets up native inputs once for the memory case.
def _pandas(path: Path, disk: bool, plans: bool) -> Query:
    import pandas as pd

    if not disk:
        birds = pd.read_parquet(path, columns=COLUMNS, engine="pyarrow", dtype_backend="pyarrow")
        reports = pa.table(REPORTS).to_pandas(types_mapper=pd.ArrowDtype)

    def run() -> list[Row]:
        if disk:
            data = pd.read_parquet(
                path, columns=COLUMNS, engine="pyarrow", dtype_backend="pyarrow",
                filters=[("body_mass_g", ">=", THRESHOLD)],
            )
        else:
            data = birds.merge(reports, how="left", on="species", sort=False)
        key = "species" if disk else "report"
        result = data.groupby(key, dropna=False, sort=False)["body_mass_g"].agg(
            ["size", "count", "mean"]
        )
        return [
            (None if pd.isna(k) else k, n, valid, None if pd.isna(avg) else avg)
            for k, n, valid, avg in result.itertuples(name=None)
        ]

    return run


def _polars(path: Path, disk: bool, plans: bool) -> Query:
    import polars as pl

    if not disk:
        birds = pl.read_parquet(path, columns=COLUMNS)
        reports = pl.DataFrame(REPORTS)

    def metrics() -> list[pl.Expr]:
        mass = pl.col("body_mass_g")
        return [pl.len().alias("rows"), mass.count().alias("valid"), mass.mean().alias("avg")]

    def scan() -> pl.LazyFrame:
        return (
            pl.scan_parquet(path)
            .filter(pl.col("body_mass_g") >= THRESHOLD)
            .select(COLUMNS)
            .group_by("species")
            .agg(metrics())
        )

    if disk and plans:
        print(scan().explain())

    def run() -> list[Row]:
        if disk:
            return scan().collect(engine="streaming").rows()
        data = birds.join(reports, on="species", how="left")
        return data.group_by("report").agg(metrics()).rows()

    return run


def _arrow(path: Path, disk: bool, plans: bool) -> Query:
    if not disk:
        birds = pq.read_table(path, columns=COLUMNS)
        reports = pa.table(REPORTS)

    def run() -> list[Row]:
        if disk:
            scanner = ds.dataset(path, format="parquet").scanner(
                columns=COLUMNS, filter=ds.field("body_mass_g") >= THRESHOLD
            )
            data = scanner.to_table()
        else:
            data = birds.join(reports, keys="species", join_type="left outer")
        key = "species" if disk else "report"
        result = data.group_by(key).aggregate(
            [([], "count_all"), ("body_mass_g", "count"), ("body_mass_g", "mean")]
        )
        return list(zip(*(column.to_pylist() for column in result.columns)))

    return run


def _duckdb(path: Path, disk: bool, plans: bool) -> Query:
    import duckdb

    db = duckdb.connect(config={"threads": 1})
    if disk:
        sql = """
            SELECT species, count(*), count(body_mass_g), avg(body_mass_g)
            FROM read_parquet(?) WHERE body_mass_g >= ?
            GROUP BY species
        """
        params = [str(path), THRESHOLD]
        if plans:
            print(db.execute("EXPLAIN " + sql, params).fetchone()[1])
    else:
        db.register("birds", pq.read_table(path, columns=COLUMNS))
        db.register("reports", pa.table(REPORTS))
        sql = """
            SELECT report, count(*), count(body_mass_g), avg(body_mass_g)
            FROM birds LEFT JOIN reports USING (species)
            GROUP BY report
        """
        params = []

    return lambda: db.execute(sql, params).fetchall()


# 2. Run in a fixed order so that repeated sessions are easy to compare.
ENGINES = {"pandas": _pandas, "polars": _polars, "pyarrow": _arrow, "duckdb": _duckdb}
