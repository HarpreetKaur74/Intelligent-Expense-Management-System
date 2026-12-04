"""Tests for the classifier pipeline, hybrid model, explanations, and insights."""

import numpy as np
import pandas as pd
import pytest

from config import CATEGORIES
from src.data_generation import generate_transactions
from src.evaluate import error_analysis, evaluate_model
from src.explain import explain_prediction
from src.features import MODEL_FEATURES, match_rule
from src.insights import generate_insights, merchant_name
from src.model_utils import HybridClassifier, predict_frame
from src.preprocessing import merchant_frequency_map
from src.train import apply_frequency_map, build_pipeline, prepare_labelled, split_frame

MIN_MACRO_F1 = 0.80


@pytest.fixture(scope="module")
def splits():
    frame = prepare_labelled(generate_transactions(2500))
    train, validation, test = split_frame(frame)
    freq_map = merchant_frequency_map(train)
    return (
        apply_frequency_map(train, freq_map),
        apply_frequency_map(validation, freq_map),
        apply_frequency_map(test, freq_map),
        freq_map,
    )


@pytest.fixture(scope="module")
def fitted(splits):
    train, _, _, _ = splits
    pipe = build_pipeline("logistic_regression")
    pipe.fit(train[MODEL_FEATURES], train["category"])
    return pipe


def test_split_is_stratified_and_disjoint(splits):
    train, validation, test, _ = splits
    total = len(train) + len(validation) + len(test)
    assert abs(len(train) / total - 0.70) < 0.02
    assert abs(len(validation) / total - 0.15) < 0.02
    assert abs(len(test) / total - 0.15) < 0.02
    assert set(train["category"]) == set(test["category"])


def test_pipeline_predicts_valid_categories_with_correct_shape(fitted, splits):
    _, _, test, _ = splits
    predictions = fitted.predict(test[MODEL_FEATURES])
    assert predictions.shape == (len(test),)
    assert set(predictions) <= set(CATEGORIES)


def test_confidence_is_a_probability(fitted, splits):
    _, _, test, _ = splits
    probabilities = fitted.predict_proba(test[MODEL_FEATURES])
    assert probabilities.shape == (len(test), len(CATEGORIES))
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    confidence = probabilities.max(axis=1)
    assert ((confidence >= 0) & (confidence <= 1)).all()


def test_model_reaches_minimum_macro_f1(fitted, splits):
    _, validation, _, _ = splits
    scores = evaluate_model(fitted, validation[MODEL_FEATURES], validation["category"])
    assert scores["f1_macro"] >= MIN_MACRO_F1
    for key in ("accuracy", "precision_macro", "recall_macro", "f1_macro"):
        assert 0.0 <= scores[key] <= 1.0
    assert "precision" in scores["per_class"]


def test_error_analysis_lists_only_mistakes(fitted, splits):
    _, validation, _, _ = splits
    mistakes = error_analysis(fitted, validation[MODEL_FEATURES], validation["category"])
    assert (mistakes["true_label"] != mistakes["predicted_label"]).all()
    assert "confidence" in mistakes.columns


def test_unseen_merchant_and_long_text_do_not_crash(fitted, splits):
    _, _, _, freq_map = splits
    bundle = {"model": fitted, "freq_map": freq_map}
    raw = pd.DataFrame(
        {
            "date": ["2026-05-01", "2026-05-02"],
            "description": ["Totally Unknown Shop XYZ", "lorem ipsum " * 400],
            "amount": [12.0, 30.0],
        }
    )
    out = predict_frame(bundle, raw)
    assert len(out) == 2
    assert out["confidence"].between(0, 1).all()
    assert out["predicted_category"].isin(CATEGORIES).all()


def test_rule_layer_matches_whole_keywords_only():
    assert match_rule("STARBUCKS LONDON 123") == ("starbucks", "food")
    assert match_rule("national rail ticket")[1] == "transport"
    assert match_rule("amazon marketplace") is None  # ambiguous merchants have no rule
    assert match_rule("") is None


def test_hybrid_rule_overrides_and_falls_back(fitted, splits):
    train, _, _, _ = splits
    hybrid = HybridClassifier(base=build_pipeline("logistic_regression")).fit(train[MODEL_FEATURES], train["category"])
    frame = train.head(1)[MODEL_FEATURES].copy()
    frame["clean_desc"] = ["netflix subscription"]
    probabilities = hybrid.predict_proba(frame)
    assert hybrid.predict(frame)[0] == "entertainment"
    assert probabilities.max() == pytest.approx(0.99)
    assert np.allclose(probabilities.sum(), 1.0)
    frame["clean_desc"] = ["zzz unknown place"]
    assert hybrid.predict(frame)[0] in CATEGORIES  # falls back to ML


def test_explanation_returns_at_most_five_word_weight_pairs(fitted, splits):
    _, _, _, freq_map = splits
    pairs = explain_prediction({"model": fitted, "freq_map": freq_map}, "NETFLIX.COM 4455", 11.99, date="2026-05-01")
    assert 1 <= len(pairs) <= 5
    assert all(isinstance(word, str) and isinstance(weight, float) and weight > 0 for word, weight in pairs)
    assert [w for _, w in pairs] == sorted((w for _, w in pairs), reverse=True)
    assert explain_prediction({"model": fitted, "freq_map": freq_map}, "1234 !!!", 5.0) == []


def test_merchant_name_handles_aliases_and_typos():
    assert merchant_name("amzn mktp order") == "Amazon"
    assert merchant_name("pos starbcks london") == "Starbucks"
    assert merchant_name("") == "Unknown"


def test_insights_report_budget_overrun_and_monthly_change():
    rows = []
    for month, food, transport in [("2026-09", 100.0, 50.0), ("2026-10", 150.0, 130.0)]:
        rows.append({"date": f"{month}-10", "amount": food, "category": "food"})
        rows.append({"date": f"{month}-12", "amount": transport, "category": "transport"})
    budgets = pd.DataFrame({"category": ["transport"], "monthly_limit": [90.0]})
    lines = generate_insights(pd.DataFrame(rows), budgets, pd.Period("2026-10"))
    text = " ".join(lines)
    assert "exceeded your transport budget by £40" in text
    assert "Food spending is up 50%" in text
