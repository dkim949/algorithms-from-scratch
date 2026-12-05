"""The shared loader reads the tracked tables in ``data/``."""

from pathlib import Path

import pytest

from utils.data_loader import load_data


def test_iris_loads_from_the_data_directory(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    frame = load_data("iris")
    assert len(frame) == 150
    assert "species" in frame.columns
    assert "petal length (cm)" in frame.columns


def test_california_housing_loads_from_the_data_directory(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    frame = load_data("california_housing")
    assert "PRICE" in frame.columns
    assert len(frame) > 1000


def test_unknown_dataset_name_raises():
    with pytest.raises(ValueError):
        load_data("not_a_dataset")


def test_loader_source_points_at_data_not_datasets():
    source = Path("utils/data_loader.py").read_text(encoding="utf-8")
    assert ' / "data"' in source
    assert "datasets/" not in source
