"""Tests for the SQLite layer. Every test uses a fresh in-memory database."""

import pytest

from src import database as db


@pytest.fixture(autouse=True)
def memory_db():
    db.init_db("sqlite:///:memory:")
    yield


def test_add_and_read_transaction():
    new_id = db.add_transaction("2026-03-01", "Tesco Express", -12.345, category="food")
    frame = db.get_transactions()
    assert len(frame) == 1
    row = frame.iloc[0]
    assert row["id"] == new_id
    assert row["amount"] == 12.34 or row["amount"] == 12.35  # stored as positive, 2 dp
    assert row["clean_description"] == "tesco express"
    assert bool(row["user_corrected"]) is False


def test_add_requires_description_and_valid_date():
    with pytest.raises(ValueError):
        db.add_transaction("2026-03-01", "   ", 5)
    with pytest.raises(ValueError):
        db.add_transaction("not a date", "x", 5)


def test_update_category_sets_user_corrected():
    new_id = db.add_transaction("2026-03-01", "Amazon", 20, category="shopping", predicted_category="shopping")
    assert db.update_category(new_id, "education") is True
    row = db.get_transactions().iloc[0]
    assert row["category"] == "education"
    assert bool(row["user_corrected"]) is True
    assert len(db.get_corrected_rows()) == 1
    assert db.update_category(9999, "food") is False
    with pytest.raises(ValueError):
        db.update_category(new_id, "not a category")


def test_delete_transaction():
    new_id = db.add_transaction("2026-03-01", "Uber", 8)
    assert db.delete_transaction(new_id) is True
    assert db.delete_transaction(new_id) is False
    assert db.get_transactions().empty


def test_add_many_skips_bad_rows_and_filters_work():
    rows = [
        {"date": "2026-01-01", "description": "Tesco", "amount": 5, "category": "food"},
        {"date": "2026-02-01", "description": "Uber", "amount": 9, "category": "transport", "is_anomaly": True},
        {"date": "2026-02-02", "description": "", "amount": 9},
        {"date": "2026-02-03", "description": "No amount", "amount": None},
    ]
    assert db.add_many(rows) == 2
    assert len(db.get_transactions({"category": "food"})) == 1
    assert len(db.get_transactions({"is_anomaly": True})) == 1
    assert len(db.get_transactions({"date_from": "2026-02-01"})) == 1
    assert db.get_transactions({"category": "rent"}).empty


def test_budgets_roundtrip_and_validation():
    assert db.get_budgets().empty
    db.set_budget("food", 200)
    db.set_budget("food", 250)  # replaces
    db.set_budget("transport", 80)
    budgets = db.get_budgets().set_index("category")["monthly_limit"]
    assert budgets["food"] == 250 and budgets["transport"] == 80
    with pytest.raises(ValueError):
        db.set_budget("pets", 10)
    with pytest.raises(ValueError):
        db.set_budget("food", -1)


def test_anomaly_and_source_updates():
    new_id = db.add_transaction("2026-03-01", "ATM", 300)
    db.update_anomalies([(new_id, True, 0.9), (12345, True, 0.1)])
    row = db.get_transactions().iloc[0]
    assert bool(row["is_anomaly"]) is True and row["anomaly_score"] == pytest.approx(0.9)
    assert db.update_source(new_id, "upload|confirmed") is True
    assert db.get_transactions().iloc[0]["source"] == "upload|confirmed"
    assert db.clear_transactions() == 1
