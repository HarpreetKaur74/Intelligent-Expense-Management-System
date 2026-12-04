"""Tests for the anomaly detectors and injection."""

import numpy as np
import pandas as pd
import pytest

from src.anomaly import (
    detect_anomalies,
    evaluate_anomaly_detector,
    inject_anomalies,
    isolation_forest_flags,
    zscore_flags,
)


@pytest.fixture()
def normal_frame():
    rng = np.random.default_rng(0)
    amounts = rng.normal(20, 2, size=120).round(2)
    return pd.DataFrame(
        {
            "description": ["tesco"] * 120,
            "category": ["food"] * 120,
            "amount": amounts,
            "merchant_freq": [120.0] * 120,
        }
    )


def test_ten_times_average_is_flagged_and_normal_rows_are_not(normal_frame):
    frame = pd.concat(
        [normal_frame, pd.DataFrame({"description": ["tesco"], "category": ["food"], "amount": [200.0], "merchant_freq": [120.0]})],
        ignore_index=True,
    )
    flags, scores = zscore_flags(frame)
    assert bool(flags.iloc[-1]) is True
    assert flags.iloc[:-1].sum() == 0
    assert scores.iloc[-1] > 3


def test_zscore_is_computed_within_category():
    frame = pd.DataFrame(
        {
            "category": ["rent"] * 30 + ["food"] * 30,
            "amount": [1000.0 + i for i in range(30)] + [10.0 + 0.1 * i for i in range(30)],
        }
    )
    flags, _ = zscore_flags(frame)
    assert not flags.any()  # 1000 is normal for rent even though it is huge for food


def test_constant_category_scores_zero():
    frame = pd.DataFrame({"category": ["a"] * 5, "amount": [5.0] * 5})
    flags, scores = zscore_flags(frame)
    assert not flags.any() and (scores == 0).all()


def test_detect_anomalies_combines_detectors(normal_frame):
    frame = pd.concat(
        [normal_frame, pd.DataFrame({"description": ["tesco"], "category": ["food"], "amount": [200.0], "merchant_freq": [120.0]})],
        ignore_index=True,
    )
    result = detect_anomalies(frame)
    assert {"anomaly_score", "is_anomaly"} <= set(result.columns)
    assert bool(result["is_anomaly"].iloc[-1])
    assert result["anomaly_score"].between(0, 1).all()
    assert result["is_anomaly"].mean() < 0.1  # most rows stay normal


def test_isolation_forest_skips_tiny_samples():
    frame = pd.DataFrame({"category": ["a"] * 10, "amount": np.arange(10.0)})
    flags, scores = isolation_forest_flags(frame)
    assert not flags.any() and (scores == 0).all()


def test_inject_anomalies_marks_the_right_rows(normal_frame):
    original = normal_frame.copy()
    out = inject_anomalies(normal_frame, k=20)
    assert len(out) > len(original)  # duplicates are appended
    assert int(out["injected"].sum()) == 20
    assert not out.iloc[: len(original)]["injected"].all()
    assert (normal_frame == original).all().all()  # input untouched
    scaled = out.iloc[: len(original)]
    scaled = scaled[scaled["injected"]]
    ratio = scaled["amount"].to_numpy() / original.loc[scaled.index, "amount"].to_numpy()
    assert ((ratio >= 5 - 1e-6) & (ratio <= 10 + 1e-6)).all()
    appended = out.iloc[len(original):]
    assert appended["injected"].all()


def test_inject_with_zero_events_changes_nothing(normal_frame):
    out = inject_anomalies(normal_frame, k=0)
    assert not out["injected"].any() and len(out) == len(normal_frame)


def test_evaluate_anomaly_detector_writes_results(tmp_path, normal_frame):
    path = tmp_path / "anomaly_results.csv"
    table = evaluate_anomaly_detector(normal_frame, k=10, output_path=path)
    assert path.exists()
    assert list(table["method"]) == ["zscore", "isolation_forest", "combined"]
    assert table[["precision", "recall", "f1"]].apply(lambda col: col.between(0, 1)).all().all()
    assert table["injected"].eq(10).all()
