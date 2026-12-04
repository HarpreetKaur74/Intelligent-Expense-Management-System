"""Explain why the model chose a category.

Logistic regression uses coefficients, Naive Bayes uses log-probability
ratios, tree models use SHAP, and every other model (or any SHAP failure)
falls back to word occlusion: remove a word and see how far the predicted
probability drops.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date as date_type

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

from src.features import MODEL_FEATURES, match_rule
from src.model_utils import HybridClassifier
from src.preprocessing import prepare

_NUMERIC_LABELS = {
    "log_amount": "amount",
    "day_of_week": "day of week",
    "month": "month",
    "merchant_freq": "merchant frequency",
}


def _display_name(feature: str) -> str:
    """Turn a ColumnTransformer feature name into something readable."""
    kind, _, raw = feature.partition("__")
    if kind == "word":
        return raw
    if kind == "char":
        return f"'{raw.strip()}' (characters)"
    if kind == "num":
        return _NUMERIC_LABELS.get(raw, raw)
    return feature


def _one_row(description: str, amount: float, when: object, freq_map: dict | None) -> pd.DataFrame:
    """Prepare a single transaction exactly like the training data."""
    raw = pd.DataFrame(
        [
            {
                "date": when if when is not None else date_type.today().isoformat(),
                "description": description,
                "amount": amount,
            }
        ]
    )
    return prepare(raw, freq_map=freq_map)


def _top(weights: dict[str, float], top_k: int) -> list[tuple[str, float]]:
    """Largest positive weights first."""
    positive = [(name, float(value)) for name, value in weights.items() if value > 0]
    positive.sort(key=lambda item: item[1], reverse=True)
    return positive[:top_k]


def _aggregate(names: np.ndarray, values: np.ndarray) -> dict[str, float]:
    """Sum contributions that map to the same display name."""
    totals: dict[str, float] = defaultdict(float)
    for name, value in zip(names, values):
        if value != 0:
            totals[_display_name(str(name))] += float(value)
    return dict(totals)


def _shap_contributions(clf: object, matrix: np.ndarray, class_index: int) -> np.ndarray:
    """SHAP values for one row and one class (handles old and new shap layouts)."""
    import shap

    values = shap.TreeExplainer(clf).shap_values(matrix)
    if isinstance(values, list):
        return np.asarray(values[class_index])[0]
    array = np.asarray(values)
    if array.ndim == 3:
        return array[0, :, class_index]
    return array[0]


def _occlusion(pipe: object, row: pd.DataFrame, class_index: int) -> dict[str, float]:
    """Probability drop for the predicted class when each word is removed."""
    base = float(pipe.predict_proba(row[MODEL_FEATURES])[0][class_index])
    words = str(row["clean_desc"].iloc[0]).split()
    weights: dict[str, float] = {}
    for position, word in enumerate(words):
        reduced = row.copy()
        reduced["clean_desc"] = " ".join(words[:position] + words[position + 1 :])
        probability = float(pipe.predict_proba(reduced[MODEL_FEATURES])[0][class_index])
        weights[word] = weights.get(word, 0.0) + (base - probability)
    return weights


def explain_prediction(
    model: object,
    description: str,
    amount: float,
    date: object = None,
    freq_map: dict | None = None,
    top_k: int = 5,
) -> list[tuple[str, float]]:
    """Return up to ``top_k`` ``(word, weight)`` pairs behind the prediction.

    ``model`` may be a saved bundle (dict with ``model`` and ``freq_map``), a
    fitted pipeline, or a ``HybridClassifier``. Positive weights pushed the
    model towards the category it predicted. Returns an empty list when the
    description has no usable text.
    """
    if isinstance(model, dict):
        freq_map = freq_map if freq_map is not None else model.get("freq_map")
        model = model["model"]

    row = _one_row(description, amount, date, freq_map)
    if row.empty:
        return []

    pipe = model
    if isinstance(model, HybridClassifier):
        if model.rule_matches(row)[0] is not None:
            matched = match_rule(description)
            keyword = matched[0] if matched else "merchant rule"
            return [(f"rule: {keyword}", 1.0)]
        pipe = model.base_

    frame = row[MODEL_FEATURES]
    probabilities = pipe.predict_proba(frame)[0]
    class_index = int(np.argmax(probabilities))
    preprocessor = pipe.named_steps["prep"]
    classifier = pipe.named_steps["clf"]
    matrix = preprocessor.transform(frame)
    matrix = matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)
    names = preprocessor.get_feature_names_out()

    try:
        if isinstance(classifier, LogisticRegression):
            coefficients = classifier.coef_
            vector = coefficients[class_index] if coefficients.shape[0] > 1 else (
                coefficients[0] if class_index == 1 else -coefficients[0]
            )
            return _top(_aggregate(names, matrix[0] * vector), top_k)
        if isinstance(classifier, MultinomialNB):
            log_prob = classifier.feature_log_prob_
            others = np.delete(log_prob, class_index, axis=0).mean(axis=0)
            return _top(_aggregate(names, matrix[0] * (log_prob[class_index] - others)), top_k)
        if isinstance(classifier, RandomForestClassifier) or type(classifier).__name__ == "LGBMClassifier":
            return _top(_aggregate(names, _shap_contributions(classifier, matrix, class_index)), top_k)
    except Exception:
        pass  # fall through to the model-agnostic method

    return _top(_occlusion(pipe, row, class_index), top_k)
