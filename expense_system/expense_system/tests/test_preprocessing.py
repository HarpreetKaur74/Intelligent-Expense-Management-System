"""Tests for cleaning, preparation, and upload validation."""

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import clean_text, prepare, validate_upload


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("TESCO STORES 1234", "tesco stores"),
        ("Amazon*Mktp #99-A", "amazon mktp a"),
        ("  Starbucks   LONDON  ", "starbucks london"),
        ("REF 12345 £9.99", "ref"),
        (None, ""),
        (float("nan"), ""),
        (12345, ""),
    ],
)
def test_clean_text_cases(raw, expected):
    assert clean_text(raw) == expected


def test_clean_text_truncates_very_long_text():
    assert len(clean_text("abc " * 5000)) <= 500


def _frame():
    return pd.DataFrame(
        {
            "date": ["2026-01-05", "2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08", "not a date"],
            "description": ["Tesco 1", "Tesco 1", "Uber", None, "Netflix", "Boots"],
            "amount": [10.0, 10.0, 20.0, 5.0, np.nan, 7.0],
            "category": ["food", "food", "transport", "food", "entertainment", "health"],
        }
    )


def test_prepare_drops_duplicates_and_missing_values():
    out = prepare(_frame())
    assert list(out["clean_desc"]) == ["tesco", "uber"]
    assert out["amount"].notna().all()
    assert len(out) == 2


def test_prepare_adds_model_columns():
    out = prepare(_frame())
    for column in ("clean_desc", "log_amount", "day_of_week", "month", "merchant_freq"):
        assert column in out.columns
    assert (out["log_amount"] >= 0).all()
    assert out["day_of_week"].between(0, 6).all()


def test_prepare_uses_supplied_frequency_map_for_unseen_merchants():
    out = prepare(_frame(), freq_map={"tesco": 7})
    assert out.loc[out["clean_desc"] == "tesco", "merchant_freq"].iloc[0] == 7
    assert out.loc[out["clean_desc"] == "uber", "merchant_freq"].iloc[0] == 0


def test_prepare_handles_empty_and_missing_columns():
    assert prepare(pd.DataFrame()).empty
    assert prepare(pd.DataFrame({"foo": [1]})).empty


def test_prepare_stores_positive_amounts():
    frame = pd.DataFrame({"date": ["2026-02-01"], "description": ["Refund shop"], "amount": [-12.5]})
    assert prepare(frame)["amount"].iloc[0] == 12.5


def test_validate_upload_accepts_good_file():
    good = pd.DataFrame({"date": ["2026-01-01"], "description": ["Tesco"], "amount": [3.2]})
    ok, message = validate_upload(good)
    assert ok and "valid" in message.lower()


def test_validate_upload_rejects_bad_files():
    assert validate_upload(pd.DataFrame())[0] is False
    assert validate_upload(None)[0] is False

    missing = pd.DataFrame({"date": ["2026-01-01"], "description": ["x"]})
    ok, message = validate_upload(missing)
    assert not ok and "amount" in message

    bad_amount = pd.DataFrame({"date": ["2026-01-01", "2026-01-02"], "description": ["a", "b"], "amount": ["x", 2]})
    ok, message = validate_upload(bad_amount)
    assert not ok and "not numeric" in message

    bad_date = pd.DataFrame({"date": ["2026-01-01", "garbage"], "description": ["a", "b"], "amount": [1, 2]})
    ok, message = validate_upload(bad_date)
    assert not ok and "date" in message.lower()
