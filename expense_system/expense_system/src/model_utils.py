"""Model helpers shared by training, retraining, explanations, and the dashboard.

The hybrid classifier lives here (not in ``train.py``) so that joblib can
unpickle it no matter which script saved the model.
"""

from __future__ import annotations

import csv
import json
import re
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone

from config import EXPERIMENT_LOG, MODELS_DIR, ensure_dirs
from src.features import MODEL_FEATURES, match_rule
from src.preprocessing import prepare

_VERSION_PATTERN = re.compile(r"model_v(\d+)\.joblib$")

LOG_COLUMNS = [
    "run_id",
    "timestamp",
    "model_name",
    "split",
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "cv_f1_macro",
    "best_params",
    "train_rows",
    "selected",
    "model_version",
]


class HybridClassifier(BaseEstimator, ClassifierMixin):
    """Rule layer first, machine-learning fallback second.

    When a whole merchant keyword from ``MERCHANT_RULES`` appears in the
    cleaned description, the rule decides the category with a fixed high
    confidence. Every other row goes to the wrapped ``base`` pipeline.
    """

    def __init__(self, base=None, rule_confidence: float = 0.99) -> None:
        self.base = base
        self.rule_confidence = rule_confidence

    def fit(self, X: pd.DataFrame, y) -> "HybridClassifier":
        """Fit a clone of the base pipeline on the training rows."""
        self.base_ = clone(self.base).fit(X, y)
        self.classes_ = self.base_.classes_
        return self

    def rule_matches(self, X: pd.DataFrame) -> list[str | None]:
        """Return the rule category for each row, or None when no rule fires."""
        hits: list[str | None] = []
        known = set(self.classes_)
        for text in X["clean_desc"].fillna("").astype(str):
            match = match_rule(text)
            hits.append(match[1] if match is not None and match[1] in known else None)
        return hits

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Probabilities from the base model, overwritten where a rule fires."""
        probabilities = np.array(self.base_.predict_proba(X), dtype=float)
        classes = list(self.classes_)
        if len(classes) < 2:
            return probabilities
        rest = (1.0 - self.rule_confidence) / (len(classes) - 1)
        for row, category in enumerate(self.rule_matches(X)):
            if category is None:
                continue
            probabilities[row, :] = rest
            probabilities[row, classes.index(category)] = self.rule_confidence
        return probabilities

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Most likely category for each row."""
        probabilities = self.predict_proba(X)
        return np.asarray(self.classes_)[probabilities.argmax(axis=1)]


def _models_dir(models_dir: Path | None) -> Path:
    """Resolve and create the models directory."""
    target = Path(models_dir) if models_dir is not None else MODELS_DIR
    target.mkdir(parents=True, exist_ok=True)
    return target


def list_versions(models_dir: Path | None = None) -> list[int]:
    """Sorted version numbers of saved models."""
    versions = []
    for path in _models_dir(models_dir).glob("model_v*.joblib"):
        found = _VERSION_PATTERN.search(path.name)
        if found:
            versions.append(int(found.group(1)))
    return sorted(versions)


def latest_version(models_dir: Path | None = None) -> int | None:
    """Highest saved version number, or None when nothing is saved."""
    versions = list_versions(models_dir)
    return versions[-1] if versions else None


def model_paths(version: int, models_dir: Path | None = None) -> tuple[Path, Path]:
    """Return the ``.joblib`` and ``.json`` paths for a version."""
    base = _models_dir(models_dir)
    return base / f"model_v{version}.joblib", base / f"model_v{version}.json"


def save_model(bundle: dict, meta: dict, models_dir: Path | None = None) -> int:
    """Write the next ``model_v{n}`` files and return n."""
    version = (latest_version(models_dir) or 0) + 1
    joblib_path, json_path = model_paths(version, models_dir)
    bundle = {**bundle, "version": version}
    joblib.dump(bundle, joblib_path)
    payload = {**meta, "version": version}
    json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return version


def load_model(version: int | None = None, models_dir: Path | None = None) -> dict | None:
    """Load a saved bundle (latest by default). Returns None if none exist."""
    chosen = version if version is not None else latest_version(models_dir)
    if chosen is None:
        return None
    joblib_path, _ = model_paths(chosen, models_dir)
    if not joblib_path.exists():
        return None
    return joblib.load(joblib_path)


def load_meta(version: int | None = None, models_dir: Path | None = None) -> dict | None:
    """Load the JSON metadata that sits next to a saved model."""
    chosen = version if version is not None else latest_version(models_dir)
    if chosen is None:
        return None
    _, json_path = model_paths(chosen, models_dir)
    if not json_path.exists():
        return None
    return json.loads(json_path.read_text(encoding="utf-8"))


def predict_frame(bundle: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Clean ``df`` and add ``predicted_category`` and ``confidence``.

    Uses the training merchant-frequency map stored in the bundle, so unseen
    merchants get a frequency of zero instead of leaking test statistics.
    """
    prepared = prepare(df, freq_map=bundle["freq_map"])
    if prepared.empty:
        prepared["predicted_category"] = pd.Series(dtype=str)
        prepared["confidence"] = pd.Series(dtype=float)
        return prepared
    model = bundle["model"]
    probabilities = model.predict_proba(prepared[MODEL_FEATURES])
    classes = np.asarray(model.classes_)
    prepared["predicted_category"] = classes[probabilities.argmax(axis=1)]
    prepared["confidence"] = probabilities.max(axis=1).astype(float)
    return prepared


def append_experiment_log(rows: list[dict], path: Path | None = None) -> Path:
    """Append result rows to the experiment log, writing the header once."""
    ensure_dirs()
    destination = Path(path) if path is not None else EXPERIMENT_LOG
    destination.parent.mkdir(parents=True, exist_ok=True)
    is_new = not destination.exists() or destination.stat().st_size == 0
    with destination.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=LOG_COLUMNS, extrasaction="ignore")
        if is_new:
            writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in LOG_COLUMNS})
    return destination


def now_iso() -> str:
    """Timestamp used in logs and metadata."""
    return datetime.now().isoformat(timespec="seconds")
