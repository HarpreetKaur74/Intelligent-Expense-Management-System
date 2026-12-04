"""Train, tune, compare, and save the transaction classifier.

Run with ``python -m src.train`` (add ``--fast`` for a quick smoke run).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from config import (
    CATEGORIES,
    CLASSIFICATION_REPORT,
    ERROR_ANALYSIS,
    FIGURES_DIR,
    MODEL_COMPARISON,
    PROCESSED_DIR,
    SEED,
    SYNTHETIC_CSV,
    ensure_dirs,
)
from src.evaluate import (
    error_analysis,
    evaluate_model,
    save_comparison_chart,
    save_confusion_matrix,
)
from src.features import MODEL_FEATURES, build_preprocessor, build_text_preprocessor
from src.model_utils import (
    HybridClassifier,
    append_experiment_log,
    now_iso,
    save_model,
)
from src.preprocessing import merchant_frequency_map, prepare

RAW_SPLIT_COLUMNS = ["date", "description", "amount", "category"]
TRAIN_CSV = PROCESSED_DIR / "train.csv"
VALIDATION_CSV = PROCESSED_DIR / "validation.csv"
TEST_CSV = PROCESSED_DIR / "test.csv"

MODEL_NAMES = ["logistic_regression", "naive_bayes", "random_forest", "gradient_boosting"]


def _optional_lightgbm() -> object | None:
    """Return the LightGBM classifier class when the package is installed."""
    try:
        from lightgbm import LGBMClassifier  # type: ignore

        return LGBMClassifier
    except Exception:  # pragma: no cover - optional dependency
        return None


def available_model_names() -> list[str]:
    """Core models plus LightGBM when it can be imported."""
    names = list(MODEL_NAMES)
    if _optional_lightgbm() is not None:
        names.append("lightgbm")
    return names


def build_pipeline(name: str, seed: int = SEED) -> Pipeline:
    """Return an unfitted ``Pipeline(prep -> clf)`` for a named model."""
    if name == "logistic_regression":
        classifier = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed)
        return Pipeline([("prep", build_preprocessor()), ("clf", classifier)])
    if name == "naive_bayes":
        return Pipeline([("prep", build_text_preprocessor()), ("clf", MultinomialNB())])
    if name == "random_forest":
        classifier = RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=seed, n_jobs=1
        )
        return Pipeline([("prep", build_preprocessor()), ("clf", classifier)])
    if name == "gradient_boosting":
        classifier = HistGradientBoostingClassifier(
            class_weight="balanced",
            early_stopping=True,
            n_iter_no_change=8,
            validation_fraction=0.1,
            random_state=seed,
        )
        return Pipeline([("prep", build_preprocessor()), ("clf", classifier)])
    if name == "lightgbm":
        lightgbm_class = _optional_lightgbm()
        if lightgbm_class is None:
            raise ValueError("lightgbm is not installed")
        classifier = lightgbm_class(class_weight="balanced", random_state=seed, n_jobs=1, verbose=-1)
        return Pipeline([("prep", build_preprocessor()), ("clf", classifier)])
    raise ValueError(f"Unknown model name: {name}")


def search_space(name: str, fast: bool = False) -> tuple[dict, str, int]:
    """Return ``(param_grid, 'grid' | 'random', n_iter)`` for a model."""
    if name == "logistic_regression":
        return {"clf__C": [1.0, 10.0] if fast else [1.0, 10.0, 50.0]}, "grid", 0
    if name == "naive_bayes":
        return {"clf__alpha": [0.1, 1.0] if fast else [0.01, 0.1, 0.5, 1.0]}, "grid", 0
    if name == "random_forest":
        grid = {
            "clf__n_estimators": [100, 200] if fast else [200, 400],
            "clf__max_depth": [None, 30],
            "clf__min_samples_leaf": [1, 2],
        }
        return grid, "random", 2 if fast else 4
    if name == "gradient_boosting":
        grid = {
            "clf__learning_rate": [0.05, 0.1, 0.2],
            "clf__max_iter": [60, 100] if fast else [100, 200],
            "clf__max_leaf_nodes": [15, 31],
        }
        return grid, "random", 2 if fast else 4
    if name == "lightgbm":
        grid = {
            "clf__n_estimators": [100, 200],
            "clf__learning_rate": [0.05, 0.1],
            "clf__num_leaves": [15, 31],
        }
        return grid, "random", 2 if fast else 4
    raise ValueError(f"Unknown model name: {name}")


def _clean_params(params: dict) -> dict:
    """Convert numpy scalars to plain Python values so they serialise to JSON."""
    cleaned: dict = {}
    for key, value in params.items():
        if isinstance(value, np.generic):
            value = value.item()
        cleaned[str(key)] = value
    return cleaned


def build_estimator(spec: dict):
    """Rebuild an unfitted estimator from a saved spec (used by retraining).

    ``spec`` is ``{"kind": "ml", "name": ..., "params": {...}}`` or
    ``{"kind": "hybrid", "base_name": ..., "params": {...}}``.
    """
    name = spec["base_name"] if spec.get("kind") == "hybrid" else spec["name"]
    pipeline = build_pipeline(name)
    params = spec.get("params") or {}
    if params:
        pipeline.set_params(**params)
    if spec.get("kind") == "hybrid":
        return HybridClassifier(base=pipeline)
    return pipeline


def load_labelled_frame(path: Path | None = None) -> pd.DataFrame:
    """Read the synthetic CSV, clean it, and keep rows that have a valid label."""
    source = Path(path) if path is not None else SYNTHETIC_CSV
    if not source.exists():
        raise FileNotFoundError(f"{source} not found. Run: python -m src.data_generation")
    return prepare_labelled(pd.read_csv(source))


def prepare_labelled(raw: pd.DataFrame) -> pd.DataFrame:
    """Prepare a raw table and keep only rows whose category is a known label."""
    frame = prepare(raw)
    if frame.empty:
        raise ValueError("No usable rows after cleaning")
    frame = frame.dropna(subset=["category"])
    frame = frame[frame["category"].isin(CATEGORIES)].reset_index(drop=True)
    if frame.empty:
        raise ValueError("No rows with a valid category label")
    return frame


def split_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified 70/15/15 split into train, validation, and test."""
    rest, test = train_test_split(
        frame, test_size=0.15, stratify=frame["category"], random_state=SEED
    )
    train, validation = train_test_split(
        rest, test_size=0.15 / 0.85, stratify=rest["category"], random_state=SEED
    )
    return (
        train.reset_index(drop=True),
        validation.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def apply_frequency_map(frame: pd.DataFrame, freq_map: dict[str, int]) -> pd.DataFrame:
    """Recompute ``merchant_freq`` from the training map only (no leakage)."""
    out = frame.copy()
    out["merchant_freq"] = out["clean_desc"].map(freq_map).fillna(0).astype(float)
    return out


def _metric_row(model_name: str, split: str, scores: dict, **extra: object) -> dict:
    """Build one comparison/log row from an ``evaluate_model`` result."""
    row = {
        "model_name": model_name,
        "split": split,
        "accuracy": scores["accuracy"],
        "precision_macro": scores["precision_macro"],
        "recall_macro": scores["recall_macro"],
        "f1_macro": scores["f1_macro"],
    }
    row.update(extra)
    return row


def tune_model(name: str, X: pd.DataFrame, y: pd.Series, fast: bool = False) -> tuple[Pipeline, dict, float]:
    """Cross-validated search for one model. Returns fitted best pipeline, params, CV F1."""
    grid, kind, n_iter = search_space(name, fast=fast)
    folds = StratifiedKFold(n_splits=3 if fast else 5, shuffle=True, random_state=SEED)
    pipeline = build_pipeline(name)
    if kind == "grid":
        search = GridSearchCV(pipeline, grid, scoring="f1_macro", cv=folds, n_jobs=-1, refit=True)
    else:
        search = RandomizedSearchCV(
            pipeline,
            grid,
            n_iter=n_iter,
            scoring="f1_macro",
            cv=folds,
            n_jobs=-1,
            random_state=SEED,
            refit=True,
        )
    search.fit(X, y)
    return search.best_estimator_, _clean_params(search.best_params_), float(search.best_score_)


def run_training(
    raw: pd.DataFrame | None = None,
    fast: bool = False,
    models_dir: Path | None = None,
    log_path: Path | None = None,
    write_reports: bool = True,
    verbose: bool = True,
) -> dict:
    """Tune every model, compare with the hybrid, pick by validation, test once."""
    ensure_dirs()
    frame = prepare_labelled(raw) if raw is not None else load_labelled_frame()
    train, validation, test = split_frame(frame)
    freq_map = merchant_frequency_map(train)
    train = apply_frequency_map(train, freq_map)
    validation = apply_frequency_map(validation, freq_map)
    test = apply_frequency_map(test, freq_map)

    if write_reports:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        train[RAW_SPLIT_COLUMNS].to_csv(TRAIN_CSV, index=False)
        validation[RAW_SPLIT_COLUMNS].to_csv(VALIDATION_CSV, index=False)
        test[RAW_SPLIT_COLUMNS].to_csv(TEST_CSV, index=False)

    extra_columns = ["description", "amount"]
    X_train, y_train = train[MODEL_FEATURES], train["category"]
    X_val, y_val = validation[MODEL_FEATURES], validation["category"]
    X_test = test[extra_columns + MODEL_FEATURES]
    y_test = test["category"]

    fitted: dict[str, object] = {}
    params: dict[str, dict] = {}
    cv_scores: dict[str, float] = {}
    rows: list[dict] = []
    for name in available_model_names():
        started = time.time()
        pipeline, best_params, cv_score = tune_model(name, X_train, y_train, fast=fast)
        scores = evaluate_model(pipeline, X_val, y_val)
        fitted[name], params[name], cv_scores[name] = pipeline, best_params, cv_score
        rows.append(
            _metric_row(name, "validation", scores, cv_f1_macro=cv_score, best_params=best_params)
        )
        if write_reports:
            save_confusion_matrix(
                y_val, scores["predictions"], FIGURES_DIR / f"confusion_matrix_{name}_validation.png"
            )
        if verbose:
            print(
                f"[{name}] cv_f1={cv_score:.3f} val_f1={scores['f1_macro']:.3f} "
                f"({time.time() - started:.0f}s) params={best_params}"
            )

    best_ml = max(fitted, key=lambda key: next(r["f1_macro"] for r in rows if r["model_name"] == key))
    hybrid = HybridClassifier(base=fitted[best_ml]).fit(X_train, y_train)
    hybrid_scores = evaluate_model(hybrid, X_val, y_val)
    hybrid_name = f"hybrid_rules_{best_ml}"
    rows.append(
        _metric_row(
            hybrid_name,
            "validation",
            hybrid_scores,
            cv_f1_macro=cv_scores[best_ml],
            best_params=params[best_ml],
        )
    )
    fitted[hybrid_name] = hybrid
    params[hybrid_name] = params[best_ml]
    if verbose:
        pure = next(r["f1_macro"] for r in rows if r["model_name"] == best_ml)
        print(f"[{hybrid_name}] val_f1={hybrid_scores['f1_macro']:.3f} (pure ML {pure:.3f})")

    # Select on validation only; ties go to the earlier (simpler) model.
    selected = rows[0]["model_name"]
    selected_score = rows[0]["f1_macro"]
    for row in rows[1:]:
        if row["f1_macro"] > selected_score + 1e-12:
            selected, selected_score = row["model_name"], row["f1_macro"]
    final = fitted[selected]

    test_scores = evaluate_model(final, X_test, y_test)
    test_row = _metric_row(
        selected,
        "test",
        test_scores,
        cv_f1_macro=cv_scores.get(selected, cv_scores[best_ml]),
        best_params=params[selected],
    )

    if selected == hybrid_name:
        spec = {"kind": "hybrid", "name": hybrid_name, "base_name": best_ml, "params": params[best_ml]}
    else:
        spec = {"kind": "ml", "name": selected, "params": params[selected]}

    bundle = {"model": final, "freq_map": freq_map, "model_name": selected, "spec": spec}
    meta = {
        "model_name": selected,
        "params": params[selected],
        "spec": spec,
        "metrics": {
            "validation": {k: next(r[k] for r in rows if r["model_name"] == selected) for k in
                           ("accuracy", "precision_macro", "recall_macro", "f1_macro")},
            "test": {k: test_scores[k] for k in
                     ("accuracy", "precision_macro", "recall_macro", "f1_macro")},
        },
        "date": now_iso(),
        "training_rows": int(len(train)),
        "seed": SEED,
    }
    version = save_model(bundle, meta, models_dir)

    run_id = time.strftime("%Y%m%d-%H%M%S")
    stamp = now_iso()
    log_rows = []
    for row in rows + [test_row]:
        log_rows.append(
            {
                **row,
                "run_id": run_id,
                "timestamp": stamp,
                "train_rows": len(train),
                "selected": row["model_name"] == selected and row["split"] in {"validation", "test"},
                "model_version": version if row["model_name"] == selected else "",
            }
        )
    append_experiment_log(log_rows, log_path)

    results = pd.DataFrame(rows + [test_row])
    if write_reports:
        results.drop(columns=["best_params"]).to_csv(MODEL_COMPARISON, index=False)
        save_confusion_matrix(y_test, test_scores["predictions"], FIGURES_DIR / "confusion_matrix.png")
        save_comparison_chart(results)
        CLASSIFICATION_REPORT.write_text(
            f"Model: {selected} (v{version})\n\n{test_scores['per_class']}", encoding="utf-8"
        )
        error_analysis(final, X_test, y_test).to_csv(ERROR_ANALYSIS, index=False)

    if verbose:
        print("\nValidation comparison (macro scores):")
        table = results[results["split"] == "validation"][
            ["model_name", "accuracy", "precision_macro", "recall_macro", "f1_macro"]
        ]
        print(table.round(3).to_string(index=False))
        print(f"\nSelected: {selected} (saved as model v{version})")
        print(
            "Test set (evaluated once): "
            f"accuracy={test_scores['accuracy']:.3f} "
            f"precision={test_scores['precision_macro']:.3f} "
            f"recall={test_scores['recall_macro']:.3f} "
            f"macro-F1={test_scores['f1_macro']:.3f}"
        )
        print(test_scores["per_class"])

    return {
        "version": version,
        "model_name": selected,
        "validation_f1": float(selected_score),
        "test_scores": {k: v for k, v in test_scores.items() if k not in {"predictions", "per_class"}},
        "results": results,
        "bundle": bundle,
    }


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Train the expense category classifier")
    parser.add_argument("--fast", action="store_true", help="smaller search, 3-fold CV (smoke run)")
    arguments = parser.parse_args()
    run_training(fast=arguments.fast)


if __name__ == "__main__":
    main()
