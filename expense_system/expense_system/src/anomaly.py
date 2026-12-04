"""Within-category z-scores, Isolation Forest, and injected-anomaly evaluation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from config import ANOMALY_RESULTS, ISO_CONTAMINATION, SEED, Z_THRESHOLD, ensure_dirs


def _group_z(values: pd.Series) -> pd.Series:
    """Z-score a category's amounts. A constant group scores zero."""
    std = float(values.std(ddof=0))
    if not np.isfinite(std) or std == 0.0:
        return pd.Series(np.zeros(len(values)), index=values.index)
    return (values - float(values.mean())) / std


def _anomaly_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Copy ``df`` and fill the columns the detectors share."""
    if df is None or df.empty:
        raise ValueError("Anomaly detection needs at least one transaction")
    if "amount" not in df.columns:
        raise ValueError("Anomaly detection needs an amount column")
    out = df.copy()
    out["amount"] = pd.to_numeric(out["amount"], errors="coerce").fillna(0.0).astype(float)
    if "category" not in out.columns:
        if "predicted_category" in out.columns:
            out["category"] = out["predicted_category"]
        else:
            out["category"] = "other"
    out["category"] = out["category"].astype(str).replace({"nan": "other", "None": "other"})
    if "predicted_category" in out.columns:
        missing = out["category"].isna() | out["category"].isin(["", "nan", "None"])
        out.loc[missing, "category"] = out.loc[missing, "predicted_category"].astype(str)
    text_column = next(
        (column for column in ("clean_desc", "clean_description", "description") if column in out.columns),
        None,
    )
    if "merchant_freq" not in out.columns:
        if text_column is None:
            out["merchant_freq"] = 1.0
        else:
            text = out[text_column].fillna("").astype(str)
            out["merchant_freq"] = text.map(text.value_counts()).astype(float)
    else:
        out["merchant_freq"] = pd.to_numeric(out["merchant_freq"], errors="coerce").fillna(0.0)
    return out


def zscore_flags(
    df: pd.DataFrame,
    threshold: float = Z_THRESHOLD,
) -> tuple[pd.Series, pd.Series]:
    """Flag amounts whose within-category z-score is at least ``threshold``.

    Returns the boolean flags and the signed z-scores, both aligned to ``df``.
    """
    work = _anomaly_frame(df)
    scores = work.groupby("category", dropna=False)["amount"].transform(_group_z)
    scores = scores.fillna(0.0).astype(float)
    scores.index = df.index
    flags = pd.Series(scores.abs().to_numpy() >= float(threshold), index=df.index)
    return flags, scores


def isolation_forest_flags(
    df: pd.DataFrame,
    contamination: float = ISO_CONTAMINATION,
) -> tuple[pd.Series, pd.Series]:
    """Fit Isolation Forest on amount, category z-score, and merchant frequency.

    Scores are oriented so larger means more unusual. Samples below 30 rows
    are not flagged: a forest is unstable on a handful of transactions.
    """
    work = _anomaly_frame(df)
    _, z_scores = zscore_flags(work, threshold=Z_THRESHOLD)
    if len(work) < 30:
        flags = pd.Series(False, index=df.index)
        scores = pd.Series(0.0, index=df.index)
        return flags, scores

    proportion = float(contamination)
    proportion = min(max(proportion, 1.0 / len(work)), 0.5)
    matrix = np.column_stack(
        [
            work["amount"].to_numpy(dtype=float),
            z_scores.to_numpy(dtype=float),
            work["merchant_freq"].to_numpy(dtype=float),
        ]
    )
    matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
    scaled = StandardScaler().fit_transform(matrix)
    forest = IsolationForest(
        contamination=proportion,
        random_state=SEED,
        n_estimators=200,
        n_jobs=1,
    )
    forest.fit(scaled)
    prediction = forest.predict(scaled)
    strength = -forest.decision_function(scaled)
    flags = pd.Series(prediction == -1, index=df.index)
    scores = pd.Series(np.asarray(strength, dtype=float), index=df.index)
    return flags, scores


def detect_anomalies(
    df: pd.DataFrame,
    threshold: float = Z_THRESHOLD,
    contamination: float = ISO_CONTAMINATION,
) -> pd.DataFrame:
    """Combine the z-score rule and Isolation Forest.

    A row is anomalous when either detector flags it. ``anomaly_score`` is
    the larger of the two scores after each is scaled to [0, 1].
    """
    z_flags, z_scores = zscore_flags(df, threshold=threshold)
    iso_flags, iso_scores = isolation_forest_flags(df, contamination=contamination)
    result = df.copy()
    z_abs = z_scores.abs().fillna(0.0)
    iso_strength = iso_scores.fillna(0.0)
    z_norm = z_abs / (float(z_abs.max()) + 1e-9)
    shifted = iso_strength - float(iso_strength.min())
    iso_norm = shifted / (float(shifted.max()) + 1e-9)
    result["anomaly_score"] = np.maximum(z_norm.to_numpy(dtype=float), iso_norm.to_numpy(dtype=float))
    result["is_anomaly"] = z_flags.to_numpy(dtype=bool) | iso_flags.to_numpy(dtype=bool)
    return result


def inject_anomalies(df: pd.DataFrame, k: int = 30) -> pd.DataFrame:
    """Multiply amounts by 5-10x and append duplicate charges.

    ``k`` anomalous events are marked ``injected=True``: about half are
    scaled source rows and the rest are appended duplicate charges. Other
    rows stay ``injected=False``. The input frame is not modified.
    """
    if k < 1:
        out = df.copy().reset_index(drop=True)
        out["injected"] = False
        return out
    if "amount" not in df.columns:
        raise ValueError("inject_anomalies needs an amount column")
    out = df.copy().reset_index(drop=True)
    out["amount"] = pd.to_numeric(out["amount"], errors="coerce").fillna(0.0)
    out["injected"] = False
    if out.empty:
        return out

    k = min(int(k), len(out))
    rng = np.random.default_rng(SEED)
    chosen = rng.choice(len(out), size=k, replace=False)
    n_scale = k // 2
    if k == 1:
        n_scale = 1
        duplicate_index = chosen[:1]
    else:
        n_scale = max(1, n_scale)
        if n_scale >= k:
            n_scale = k - 1
        duplicate_index = chosen[n_scale:]
    scale_index = chosen[:n_scale]
    factors = rng.uniform(5.0, 10.0, size=len(scale_index))
    out.loc[scale_index, "amount"] = out.loc[scale_index, "amount"].to_numpy(dtype=float) * factors
    out.loc[scale_index, "injected"] = True
    duplicates = out.loc[list(duplicate_index)].copy()
    duplicates["injected"] = True
    # Duplicate charges copy the pre-existing amount of an untouched source row.
    out = pd.concat([out, duplicates], ignore_index=True)
    return out


def _binary_scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | int]:
    """Precision, recall, F1, and false-alarm count for a boolean detector."""
    truth = np.asarray(y_true, dtype=bool)
    pred = np.asarray(y_pred, dtype=bool)
    true_positive = int((pred & truth).sum())
    false_positive = int((pred & ~truth).sum())
    false_negative = int((~pred & truth).sum())
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "false_alarms": false_positive,
        "injected": int(truth.sum()),
        "flagged": int(pred.sum()),
    }


def evaluate_anomaly_detector(
    df: pd.DataFrame,
    k: int | None = None,
    output_path: Path | None = None,
) -> pd.DataFrame:
    """Compare z-score, Isolation Forest, and the combined rule on injected rows.

    The result table is written to ``reports/anomaly_results.csv`` unless
    ``output_path`` is set.
    """
    if "category" not in df.columns or "amount" not in df.columns:
        raise ValueError("Anomaly evaluation needs amount and category columns")
    event_count = k if k is not None else max(20, int(round(0.03 * len(df))))
    injected = inject_anomalies(df, k=event_count)
    truth = injected["injected"].to_numpy(dtype=bool)
    z_flags, _ = zscore_flags(injected, threshold=Z_THRESHOLD)
    iso_flags, _ = isolation_forest_flags(injected, contamination=ISO_CONTAMINATION)
    combined = detect_anomalies(injected)
    methods = {
        "zscore": z_flags.to_numpy(dtype=bool),
        "isolation_forest": iso_flags.to_numpy(dtype=bool),
        "combined": combined["is_anomaly"].to_numpy(dtype=bool),
    }
    rows = []
    for name, prediction in methods.items():
        scores = _binary_scores(truth, prediction)
        scores["method"] = name
        rows.append(scores)
    table = pd.DataFrame(rows)[
        ["method", "precision", "recall", "f1", "false_alarms", "injected", "flagged"]
    ]
    destination = output_path or ANOMALY_RESULTS
    ensure_dirs()
    destination.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(destination, index=False)
    return table


def main() -> None:
    """Evaluate detectors on the synthetic file when it exists."""
    from config import SYNTHETIC_CSV
    from src.preprocessing import prepare

    if not SYNTHETIC_CSV.exists():
        raise FileNotFoundError("Generate data first: python -m src.data_generation")
    frame = prepare(pd.read_csv(SYNTHETIC_CSV))
    frame = frame.dropna(subset=["category"])
    table = evaluate_anomaly_detector(frame)
    print(table.to_string(index=False))
    print(f"Saved {ANOMALY_RESULTS}")


if __name__ == "__main__":
    main()
