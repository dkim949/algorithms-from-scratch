"""Replay the synthetic R4 temporal splits without reading or writing data.

Sales use MAE = mean(abs(y - forecast)). Telemetry uses point F1 =
2 * true positives / (predicted positives + observed positives).
Two deliberately leaked scores illustrate why a metric cannot audit data access.
"""

import numpy as np


# 1. Predict all 30 days from a fixed origin for each series.
def sales_fixture(seed: int = 42) -> np.ndarray:
    """Generate eight series, each starting on a Monday."""
    rng = np.random.default_rng(seed)
    trend = np.linspace(10, 30, 120)
    weekly = 5 * np.sin(2 * np.pi * np.arange(120) / 7)
    noise = rng.normal(0, 2, (8, 120))
    return np.maximum(0, trend + weekly + noise + np.arange(8)[:, None])


def forecasts(train: np.ndarray, horizon: int) -> dict[str, np.ndarray]:
    """Forecast one series using only the observed prefix."""
    target_days = np.arange(len(train), len(train) + horizon)
    line = np.polyfit(np.arange(len(train)), train, 1)
    # R4 used raw weekday means, even though the line already includes trend.
    weekday = np.array([train[d::7].mean() for d in range(7)])
    adjustment = weekday[target_days % 7] - weekday.mean()
    return {
        "last": np.full(horizon, train[-1]),
        "week_mean": np.full(horizon, train[-7:].mean()),
        "week_repeat": train[-7:][np.arange(horizon) % 7],
        "trend_weekday": np.polyval(line, target_days) + adjustment,
    }


def sales_mae(seed: int = 42) -> dict[str, float]:
    """Average equally over days and series, with a separate leakage control."""
    sales = sales_fixture(seed)
    errors = {}
    for series in sales:
        train, test = series[:90], series[90:]
        for rule, forecast in forecasts(train, len(test)).items():
            errors.setdefault(rule, []).append(np.abs(test - forecast))
    scores = {rule: float(np.mean(values)) for rule, values in errors.items()}
    future = sales[:, 90:]
    leaked = future.mean(axis=1, keepdims=True)
    scores["excluded_future_mean"] = float(np.mean(np.abs(future - leaked)))
    return scores


# 2. Compare a frozen threshold with random guesses and a forbidden refit.
def telemetry_fixture(seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Inject six rectangular events into four noisy channels."""
    rng = np.random.default_rng(seed)
    steps = np.arange(500)
    channels = np.column_stack([
        np.sin(0.05 * steps + c) + rng.normal(0, 0.3, len(steps)) for c in range(4)
    ])
    labels = np.zeros(len(steps), dtype=bool)
    for _ in range(6):
        start = rng.integers(50, len(steps) - 40)
        stop = start + rng.integers(8, 25)
        channel = rng.integers(0, 4)
        channels[start:stop, channel] += rng.uniform(3.5, 6.0)
        labels[start:stop] = True
    return channels, labels


def point_f1(labels: np.ndarray, predictions: np.ndarray) -> float:
    """Calculate binary F1 for individual timestamps."""
    positives = np.count_nonzero(labels) + np.count_nonzero(predictions)
    return 2 * np.count_nonzero(labels & predictions) / positives if positives else 0.0


def telemetry_scores(seed: int = 42) -> dict[str, float]:
    """Count contiguous runs separately from timestamps in the last 150 steps."""
    channels, labels = telemetry_fixture(seed)
    levels = np.abs(channels)
    threshold = np.percentile(levels[:350], 99)
    peaks = levels[350:].max(axis=1)
    test = labels[350:]
    starts = test & ~np.r_[False, test[:-1]]
    guesses = np.random.default_rng(seed).integers(0, 2, size=len(test))
    return {
        "positive_points": int(test.sum()),
        "episodes": int(starts.sum()),
        "threshold": float(threshold),
        "point_f1": point_f1(test, peaks > threshold),
        "random_f1": point_f1(test, guesses),
        "excluded_full_series_f1": point_f1(test, peaks > np.percentile(levels, 99)),
    }


if __name__ == "__main__":
    print("R4 synthetic controls (seed 42). Exclude leaked values from comparisons.")
    print("Sales MAE (8 series, 90 train / 30 test days)")
    for name, value in sales_mae().items():
        print(f"  {name} = {value:.4f}")
    print("Telemetry (350 train / 150 test steps)")
    for name, value in telemetry_scores().items():
        formatted = str(value) if isinstance(value, int) else f"{value:.4f}"
        print(f"  {name} = {formatted}")
