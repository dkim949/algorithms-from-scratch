"""Load the shared teaching tables from ``data/``.

Paths are resolved from this file, so the working directory does not matter.
``load_data`` returns a pandas frame. ``load_data_polars`` imports polars
only when it is called.
"""

from pathlib import Path

import pandas as pd

_DATA_DIR = Path(__file__).resolve().parents[1] / "data"
_FILES = {
    "california_housing": "california_housing.csv",
    "iris": "iris.csv",
}


def _dataset_path(dataset_name: str) -> Path:
    try:
        filename = _FILES[dataset_name]
    except KeyError as exc:
        known = ", ".join(sorted(_FILES))
        raise ValueError(f"Invalid dataset name. Choose one of: {known}.") from exc
    return _DATA_DIR / filename


def load_data(dataset_name: str) -> pd.DataFrame:
    """Load ``iris`` or ``california_housing`` as a pandas data frame."""
    return pd.read_csv(_dataset_path(dataset_name))


def load_data_polars(dataset_name: str):
    """Load the same table with polars. Polars is imported on demand."""
    import polars as pl

    return pl.read_csv(_dataset_path(dataset_name))
