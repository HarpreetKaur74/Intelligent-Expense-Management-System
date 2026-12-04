"""Metrics, error analysis, and report figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from config import CATEGORIES, FIGURE_DPI, FIGURES_DIR

METRIC_KEYS = ("accuracy", "precision_macro", "recall_macro", "f1_macro")


def evaluate_model(pipe, X: pd.DataFrame, y) -> dict:
    """Score a fitted pipeline.

    Returns accuracy and macro precision, recall, and F1, plus the text
    classification report. No figures are written here.
    """
    predictions = pipe.predict(X)
    labels = np.asarray(y)
    report = classification_report(labels, predictions, zero_division=0)
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision_macro": float(precision_score(labels, predictions, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(labels, predictions, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "per_class": report,
        "predictions": predictions,
    }


def error_analysis(pipe, X: pd.DataFrame, y) -> pd.DataFrame:
    """Return the rows whose predicted category does not match the label."""
    scored = evaluate_model(pipe, X, y)
    frame = X.copy().reset_index(drop=True)
    frame["true_label"] = np.asarray(y)
    frame["predicted_label"] = scored["predictions"]
    if hasattr(pipe, "predict_proba"):
        probabilities = pipe.predict_proba(X)
        frame["confidence"] = probabilities.max(axis=1)
    mistakes = frame[frame["true_label"].astype(str) != frame["predicted_label"].astype(str)]
    return mistakes.reset_index(drop=True)


def save_confusion_matrix(y_true, y_pred, path: Path | None = None) -> Path:
    """Save a labelled confusion-matrix heatmap at 300 dpi."""
    destination = path or (FIGURES_DIR / "confusion_matrix.png")
    matrix = confusion_matrix(y_true, y_pred, labels=CATEGORIES)
    fig, axis = plt.subplots(figsize=(8.5, 7))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks(range(len(CATEGORIES)))
    axis.set_yticks(range(len(CATEGORIES)))
    axis.set_xticklabels(CATEGORIES, rotation=40, ha="right")
    axis.set_yticklabels(CATEGORIES)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("True")
    axis.set_title("Test set confusion matrix")
    peak = float(matrix.max()) if matrix.size else 0.0
    cutoff = peak / 2 if peak else 0.0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = int(matrix[row, column])
            axis.text(
                column,
                row,
                str(value),
                ha="center",
                va="center",
                color="white" if value > cutoff else "black",
                fontsize=8,
            )
    fig.colorbar(image, ax=axis, fraction=0.046)
    fig.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=FIGURE_DPI)
    plt.close(fig)
    return destination


def save_comparison_chart(results: pd.DataFrame, path: Path | None = None) -> Path:
    """Save a bar chart of validation macro-F1 for each model."""
    destination = path or (FIGURES_DIR / "model_comparison.png")
    plot_frame = results.copy()
    if "split" in plot_frame.columns:
        validation = plot_frame[plot_frame["split"] == "validation"]
        if not validation.empty:
            plot_frame = validation
    plot_frame = plot_frame.sort_values("f1_macro", ascending=False)
    fig, axis = plt.subplots(figsize=(8.5, 4.8))
    positions = np.arange(len(plot_frame))
    axis.bar(positions, plot_frame["f1_macro"], color="#3D5A80")
    axis.set_xticks(positions)
    axis.set_xticklabels(plot_frame["model_name"], rotation=20, ha="right")
    axis.set_ylim(0, 1)
    axis.set_ylabel("Macro-F1")
    axis.set_xlabel("Model")
    axis.set_title("Validation macro-F1 by model")
    for position, score in zip(positions, plot_frame["f1_macro"]):
        axis.text(position, min(0.97, float(score) + 0.02), f"{float(score):.2f}", ha="center", fontsize=8)
    fig.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=FIGURE_DPI)
    plt.close(fig)
    return destination
