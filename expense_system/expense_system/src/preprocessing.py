"""Cleaning, feature columns, and upload validation."""

from __future__ import annotations

import re
from collections.abc import Mapping

import numpy as np
import pandas as pd

from config import UPLOAD_COLUMNS

_TOKEN = re.compile(r"[^a-z\s]+")
_SPACE = re.compile(r"\s+")
_MAX_CHARS = 500

PREPARED_COLUMNS = [
    "date",
    "description",
    "amount",
    "category",
    "clean_desc",
    "log_amount",
    "day_of_week",
    "month",
    "merchant_freq",
]


def clean_text(s: str) -> str:
    """Lower-case text, strip digits and symbols, and collapse whitespace.

    Non-text values become an empty string. Very long descriptions are
    truncated so a single pasted receipt cannot dominate the vectoriser.
    """
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    text = str(s).lower()
    text = _TOKEN.sub(" ", text)
    text = _SPACE.sub(" ", text).strip()
    return text[:_MAX_CHARS]


def parse_dates(series: pd.Series) -> pd.Series:
    """Parse dates, retrying day-first format when most values fail."""
    primary = pd.to_datetime(series, errors="coerce", dayfirst=False)
    if len(series) == 0:
        return primary
    if float(primary.isna().mean()) > 0.5:
        secondary = pd.to_datetime(series, errors="coerce", dayfirst=True)
        if int(secondary.notna().sum()) > int(primary.notna().sum()):
            return secondary
    return primary


def merchant_frequency_map(df: pd.DataFrame) -> dict[str, int]:
    """Count cleaned descriptions. Fit this on the training split only."""
    if "clean_desc" not in df.columns:
        raise ValueError("clean_desc is required to count merchants")
    counts = df["clean_desc"].value_counts()
    return {str(key): int(value) for key, value in counts.items()}


def _empty_prepared() -> pd.DataFrame:
    """Return a zero-row frame with the prepared schema."""
    frame = pd.DataFrame(columns=PREPARED_COLUMNS)
    return frame


def prepare(
    df: pd.DataFrame,
    freq_map: Mapping[str, float] | None = None,
) -> pd.DataFrame:
    """Drop broken rows and add the columns the model expects.

    Duplicates are removed on date, description, amount, and category when
    those columns exist. Rows missing a description, amount, or parseable
    date are dropped. ``merchant_freq`` is computed inside ``df`` unless
    ``freq_map`` is supplied (the training map, used for validation and test).
    Amounts are stored as positive spend magnitudes.
    """
    if df is None or df.empty:
        return _empty_prepared()

    frame = df.copy()
    frame.columns = [str(column).strip().lower() for column in frame.columns]
    if "description" not in frame.columns or "amount" not in frame.columns:
        return _empty_prepared()
    if "date" not in frame.columns:
        return _empty_prepared()
    if "category" not in frame.columns:
        frame["category"] = np.nan

    frame["amount"] = pd.to_numeric(frame["amount"], errors="coerce")
    frame["date"] = parse_dates(frame["date"])
    duplicate_keys = [
        column
        for column in ("date", "description", "amount", "category")
        if column in frame.columns
    ]
    frame = frame.drop_duplicates(subset=duplicate_keys)
    frame = frame.dropna(subset=["description", "amount", "date"])
    frame = frame[np.isfinite(frame["amount"].to_numpy(dtype=float))]
    if frame.empty:
        return _empty_prepared()

    frame["amount"] = frame["amount"].abs().round(2)
    frame["description"] = frame["description"].astype(str)
    frame["clean_desc"] = frame["description"].map(clean_text)
    frame = frame[frame["clean_desc"].str.len() > 0]
    if frame.empty:
        return _empty_prepared()

    frame["log_amount"] = np.log1p(frame["amount"].to_numpy(dtype=float))
    frame["day_of_week"] = frame["date"].dt.dayofweek.astype(int)
    frame["month"] = frame["date"].dt.month.astype(int)
    if freq_map is None:
        counts = merchant_frequency_map(frame)
    else:
        counts = freq_map
    frame["merchant_freq"] = frame["clean_desc"].map(counts).fillna(0).astype(float)
    frame = frame.reset_index(drop=True)
    ordered = [column for column in PREPARED_COLUMNS if column in frame.columns]
    extras = [column for column in frame.columns if column not in ordered]
    return frame[ordered + extras]


def validate_upload(df: pd.DataFrame) -> tuple[bool, str]:
    """Check that an uploaded table can be imported.

    Required columns are date, description, and amount. Amounts must be
    numeric and dates must parse. A few bad rows are reported with counts
    rather than a generic failure.
    """
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return False, "The file is empty. Upload a CSV with date, description, and amount columns."

    frame = df.copy()
    frame.columns = [str(column).strip().lower() for column in frame.columns]
    missing = [column for column in UPLOAD_COLUMNS if column not in frame.columns]
    if missing:
        return False, (
            "Missing required columns: "
            + ", ".join(missing)
            + ". The file needs date, description, and amount."
        )

    if frame["description"].isna().all() or (frame["description"].astype(str).str.strip() == "").all():
        return False, "The description column is empty."

    amounts = pd.to_numeric(frame["amount"], errors="coerce")
    bad_amounts = int(amounts.isna().sum())
    if bad_amounts == len(frame):
        return False, "The amount column has no numeric values."
    if bad_amounts:
        return False, f"{bad_amounts} amount value(s) are not numeric."

    dates = parse_dates(frame["date"])
    bad_dates = int(dates.isna().sum())
    if bad_dates == len(frame):
        return False, "The date column could not be parsed. Use YYYY-MM-DD."
    if bad_dates:
        return False, f"{bad_dates} date value(s) could not be parsed. Use YYYY-MM-DD."

    return True, f"File looks valid ({len(frame)} rows)."
