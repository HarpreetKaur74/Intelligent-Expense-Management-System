"""Sklearn preprocessors. Vectorisers live inside pipelines to avoid leakage."""

from __future__ import annotations

import re

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

from config import MERCHANT_RULES
from src.preprocessing import clean_text  # noqa: E402

MODEL_FEATURES: list[str] = ["clean_desc", "log_amount", "day_of_week", "month", "merchant_freq"]
NUMERIC_FEATURES: list[str] = ["log_amount", "day_of_week", "month", "merchant_freq"]

WORD_MAX_FEATURES = 800
CHAR_MAX_FEATURES = 400

_RULES = sorted(MERCHANT_RULES.items(), key=lambda item: len(item[0]), reverse=True)


def _word_vectoriser() -> TfidfVectorizer:
    """Word unigrams and bigrams on the cleaned description."""
    return TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        max_features=WORD_MAX_FEATURES,
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
    )


def _char_vectoriser() -> TfidfVectorizer:
    """Character n-grams so typos and abbreviations still match."""
    return TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        max_features=CHAR_MAX_FEATURES,
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
    )


def build_preprocessor() -> ColumnTransformer:
    """TF-IDF word and character features plus scaled numeric columns.

    A fresh transformer is returned on every call so pipelines do not share
    a fitted vocabulary. ``sparse_threshold=0`` keeps a dense matrix, which
    the tree models and the explainer can both read.
    """
    return ColumnTransformer(
        transformers=[
            ("word", _word_vectoriser(), "clean_desc"),
            ("char", _char_vectoriser(), "clean_desc"),
            ("num", StandardScaler(), NUMERIC_FEATURES),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )


def build_text_preprocessor() -> ColumnTransformer:
    """TF-IDF only, for Multinomial Naive Bayes.

    Scaled numeric features can be negative, which Naive Bayes rejects.
    """
    return ColumnTransformer(
        transformers=[
            ("word", _word_vectoriser(), "clean_desc"),
            ("char", _char_vectoriser(), "clean_desc"),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )


def match_rule(text: str) -> tuple[str, str] | None:
    """Return ``(keyword, category)`` when a whole merchant keyword matches.

    Longer keywords are tried first so ``national rail`` wins over a shorter
    token. Text is cleaned before matching.
    """
    cleaned = clean_text(text)
    if not cleaned:
        return None
    for keyword, category in _RULES:
        if re.search(rf"\b{re.escape(keyword)}\b", cleaned):
            return keyword, category
    return None
