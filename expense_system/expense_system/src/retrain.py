"""Retrain with user corrections and keep the new model only if it is not worse.

Run with ``python -m src.retrain`` or use the button in the dashboard.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from config import CATEGORIES, PROCESSED_DIR, SEED
from src.evaluate import evaluate_model
from src.features import MODEL_FEATURES
from src.model_utils import append_experiment_log, load_model, now_iso, save_model
from src.preprocessing import merchant_frequency_map
from src.train import (
    RAW_SPLIT_COLUMNS,
    TEST_CSV,
    TRAIN_CSV,
    apply_frequency_map,
    build_estimator,
    prepare_labelled,
)

SCORE_KEYS = ("accuracy", "precision_macro", "recall_macro", "f1_macro")


def _row_key(frame: pd.DataFrame) -> pd.Series:
    """Identify a transaction by date, description, and amount."""
    dates = pd.to_datetime(frame["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    amounts = pd.to_numeric(frame["amount"], errors="coerce").abs().round(2)
    return dates.astype(str) + "|" + frame["description"].astype(str).str.strip() + "|" + amounts.astype(str)


def _usable_corrections(corrected: pd.DataFrame, test_raw: pd.DataFrame) -> pd.DataFrame:
    """Keep valid labels and drop anything that is also in the held-out test set."""
    if corrected is None or corrected.empty:
        return pd.DataFrame(columns=RAW_SPLIT_COLUMNS)
    frame = corrected.copy()
    frame = frame[frame["category"].isin(CATEGORIES)]
    frame = frame[RAW_SPLIT_COLUMNS]
    if frame.empty:
        return frame
    forbidden = set(_row_key(test_raw))
    return frame[~_row_key(frame).isin(forbidden)].reset_index(drop=True)


def retrain(
    corrected: pd.DataFrame | None = None,
    models_dir: Path | None = None,
    train_csv: Path | None = None,
    test_csv: Path | None = None,
    log_path: Path | None = None,
) -> dict:
    """Retrain on original data plus corrections; save only if macro-F1 is not worse.

    Returns a dictionary with ``saved``, ``old_f1``, ``new_f1``, the versions,
    the number of corrections used, and a human-readable ``message``.
    """
    current = load_model(models_dir=models_dir)
    if current is None:
        raise FileNotFoundError("No trained model found. Run: python -m src.train")
    train_path = Path(train_csv) if train_csv is not None else TRAIN_CSV
    test_path = Path(test_csv) if test_csv is not None else TEST_CSV
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(f"Missing {train_path.name} or {test_path.name}. Run: python -m src.train")

    if corrected is None:
        from src import database

        corrected = database.get_corrected_rows()

    train_raw = pd.read_csv(train_path)
    test_raw = pd.read_csv(test_path)
    extra = _usable_corrections(corrected, test_raw)
    old_version = int(current.get("version", 0))

    test_prepared = prepare_labelled(test_raw)
    old_scores = evaluate_model(
        current["model"],
        apply_frequency_map(test_prepared, current["freq_map"])[MODEL_FEATURES],
        test_prepared["category"],
    )
    old_f1 = float(old_scores["f1_macro"])

    result = {
        "saved": False,
        "old_version": old_version,
        "new_version": None,
        "old_f1": old_f1,
        "new_f1": old_f1,
        "corrections_used": int(len(extra)),
        "message": "",
    }
    if extra.empty:
        result["message"] = "No usable corrected rows yet. Correct some predictions first; keeping the current model."
        print(result["message"])
        return result

    combined = prepare_labelled(pd.concat([train_raw[RAW_SPLIT_COLUMNS], extra], ignore_index=True))
    freq_map = merchant_frequency_map(combined)
    combined = apply_frequency_map(combined, freq_map)
    estimator = build_estimator(current["spec"])
    estimator.fit(combined[MODEL_FEATURES], combined["category"])

    new_scores = evaluate_model(
        estimator,
        apply_frequency_map(test_prepared, freq_map)[MODEL_FEATURES],
        test_prepared["category"],
    )
    new_f1 = float(new_scores["f1_macro"])
    result["new_f1"] = new_f1

    keep = new_f1 >= old_f1 - 1e-12
    if keep:
        bundle = {
            "model": estimator,
            "freq_map": freq_map,
            "model_name": current["model_name"],
            "spec": current["spec"],
        }
        meta = {
            "model_name": current["model_name"],
            "params": current["spec"].get("params", {}),
            "spec": current["spec"],
            "metrics": {"test": {key: float(new_scores[key]) for key in SCORE_KEYS}},
            "date": now_iso(),
            "training_rows": int(len(combined)),
            "seed": SEED,
            "retrained_from": old_version,
            "corrections_used": int(len(extra)),
        }
        result["new_version"] = save_model(bundle, meta, models_dir)
        result["saved"] = True
        result["message"] = (
            f"Saved model v{result['new_version']}: macro-F1 {old_f1:.3f} -> {new_f1:.3f} "
            f"using {len(extra)} corrected row(s)."
        )
    else:
        result["message"] = (
            f"Kept model v{old_version}: the retrained model scored macro-F1 {new_f1:.3f}, "
            f"which is worse than {old_f1:.3f}."
        )

    append_experiment_log(
        [
            {
                "run_id": f"retrain-{now_iso()}",
                "timestamp": now_iso(),
                "model_name": current["model_name"],
                "split": "retrain_test",
                **{key: float(new_scores[key]) for key in SCORE_KEYS},
                "cv_f1_macro": "",
                "best_params": current["spec"].get("params", {}),
                "train_rows": int(len(combined)),
                "selected": keep,
                "model_version": result["new_version"] or "",
            }
        ],
        log_path,
    )
    print(result["message"])
    return result


def main() -> None:
    """Command-line entry point."""
    retrain()


if __name__ == "__main__":
    main()
