"""Synthetic bank transactions and loaders for public CSV extracts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from config import CATEGORIES, SEED, SYNTHETIC_CSV, ensure_dirs

# Canonical merchant, (low amount, high amount). Names survive clean_text.
CATEGORY_MERCHANTS: dict[str, list[tuple[str, tuple[float, float]]]] = {
    "food": [
        ("tesco", (4, 70)),
        ("sainsburys", (5, 80)),
        ("asda", (4, 75)),
        ("lidl", (3, 45)),
        ("aldi", (3, 40)),
        ("starbucks", (2.4, 8)),
        ("mcdonalds", (3, 14)),
        ("greggs", (2, 10)),
        ("deliveroo", (12, 40)),
        ("nandos", (15, 48)),
    ],
    "transport": [
        ("uber", (5, 32)),
        ("tfl", (2, 12)),
        ("shell", (25, 90)),
        ("bp", (25, 85)),
        ("trainline", (12, 110)),
        ("national rail", (15, 140)),
    ],
    "utilities": [
        ("british gas", (40, 160)),
        ("thames water", (20, 70)),
        ("edf energy", (40, 150)),
        ("vodafone", (12, 55)),
        ("bt", (25, 70)),
    ],
    "shopping": [
        ("amazon", (8, 120)),
        ("argos", (10, 150)),
        ("ikea", (15, 200)),
        ("primark", (6, 60)),
        ("asos", (12, 90)),
        ("tesco", (8, 80)),
    ],
    "health": [
        ("boots", (4, 35)),
        ("pharmacy", (6, 40)),
        ("nhs", (10, 80)),
        ("specsavers", (20, 180)),
    ],
    "education": [
        ("udemy", (12, 80)),
        ("coursera", (20, 90)),
        ("waterstones", (6, 35)),
        ("amazon", (8, 40)),
    ],
    "entertainment": [
        ("netflix", (8, 18)),
        ("spotify", (6, 15)),
        ("cineworld", (8, 30)),
        ("steam", (5, 60)),
        ("ticketmaster", (20, 120)),
    ],
    "rent": [
        ("landlord", (700, 1600)),
        ("rent", (700, 1600)),
    ],
    "other": [
        ("atm", (10, 200)),
        ("paypal", (5, 80)),
        ("transfer", (10, 250)),
        ("cash", (10, 100)),
    ],
}

# Merchants that legitimately appear in more than one category.
SHARED_MERCHANTS: dict[str, dict[str, float]] = {
    "amazon": {"shopping": 0.75, "education": 0.25},
    "tesco": {"food": 0.8, "shopping": 0.2},
}

CATEGORY_WEIGHTS: dict[str, float] = {
    "food": 0.22,
    "shopping": 0.20,
    "transport": 0.14,
    "entertainment": 0.12,
    "utilities": 0.10,
    "rent": 0.08,
    "other": 0.07,
    "health": 0.04,
    "education": 0.03,
}

ABBREVIATIONS: dict[str, list[str]] = {
    "starbucks": ["STARBX", "SBX", "STARBUCKS"],
    "mcdonalds": ["MCD", "MCDONALDS"],
    "sainsburys": ["SAINS", "SAINSBURYS"],
    "amazon": ["AMZN", "AMZN MKTP", "AMAZON"],
    "national rail": ["NAT RAIL", "NATIONAL RAIL"],
    "british gas": ["BRIT GAS", "BRITISH GAS"],
    "thames water": ["THAMES WTR", "THAMES WATER"],
    "edf energy": ["EDF", "EDF ENERGY"],
    "ticketmaster": ["TKTMASTER", "TICKETMASTER"],
    "deliveroo": ["DELIVEROO", "DLVROO"],
}

CONTEXT_WORDS: dict[tuple[str, str], list[str]] = {
    ("amazon", "education"): ["kindle", "textbook", "ebook"],
    ("amazon", "shopping"): ["marketplace", "order", "retail"],
    ("tesco", "food"): ["grocery", "express"],
    ("tesco", "shopping"): ["clothing", "homeware"],
}

_CITIES = ["LONDON", "MANCHESTER", "BIRMINGHAM", "LEEDS", "BRISTOL", "GLASGOW"]
_CHANNELS = ["POS", "CARD", "VISA", "DEBIT", "PAYMENT", "SUMUP"]
_SCHEMA = ["date", "description", "amount", "category"]


def _typo(rng: np.random.Generator, token: str) -> str:
    """Apply one small spelling error to a merchant token."""
    if len(token) < 5 or " " in token:
        return token
    chars = list(token)
    if rng.random() < 0.5:
        index = int(rng.integers(1, len(chars) - 1))
        del chars[index]
    else:
        index = int(rng.integers(0, len(chars) - 1))
        chars[index], chars[index + 1] = chars[index + 1], chars[index]
    return "".join(chars)


def _render_description(
    rng: np.random.Generator,
    merchant: str,
    category: str,
) -> str:
    """Build a messy description: abbreviation, typo, city, and reference number."""
    options = ABBREVIATIONS.get(merchant, [merchant])
    token = options[int(rng.integers(0, len(options)))] if rng.random() < 0.4 else merchant
    if rng.random() < 0.22:
        token = _typo(rng, token)
    extras = CONTEXT_WORDS.get((merchant, category), [])
    if extras and rng.random() < 0.85:
        token = f"{token} {extras[int(rng.integers(0, len(extras)))]}"
    if rng.random() < 0.3:
        token = f"{token} {_CITIES[int(rng.integers(0, len(_CITIES)))]}"
    if rng.random() < 0.45:
        token = f"{token} REF {int(rng.integers(10000, 99999))}"
    if rng.random() < 0.4:
        channel = _CHANNELS[int(rng.integers(0, len(_CHANNELS)))]
        token = f"{channel} {token}"
    roll = float(rng.random())
    if roll < 0.34:
        return token.upper()
    if roll < 0.67:
        return token.lower()
    return token.title()


def _sample_merchant(
    rng: np.random.Generator,
    category: str,
) -> tuple[str, str, float]:
    """Return merchant, possibly revised category, and a positive amount."""
    if rng.random() < 0.16:
        merchant = list(SHARED_MERCHANTS)[int(rng.integers(0, len(SHARED_MERCHANTS)))]
        mix = SHARED_MERCHANTS[merchant]
        names = list(mix)
        probabilities = np.array([mix[name] for name in names], dtype=float)
        probabilities = probabilities / probabilities.sum()
        category = str(rng.choice(names, p=probabilities))
        bounds = (8.0, 90.0) if merchant == "amazon" else (5.0, 75.0)
    else:
        choices = CATEGORY_MERCHANTS[category]
        merchant, bounds = choices[int(rng.integers(0, len(choices)))]
    low, high = bounds
    amount = float(rng.uniform(low, high))
    if rng.random() < 0.18:
        amount *= float(rng.uniform(0.45, 2.1))
    amount = round(max(0.5, amount), 2)
    return merchant, category, amount


def generate_transactions(n: int = 6000) -> pd.DataFrame:
    """Generate a messy, imbalanced transaction table.

    About 2% of rows have one field removed and about 1% of rows are exact
    duplicates. Food spending is lifted in October 2026 so month-on-month
    insights have a real signal. Amounts are positive spend values.
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    unknown = [name for name in CATEGORIES if name not in CATEGORY_WEIGHTS]
    if unknown:
        raise ValueError(f"Missing category weights for: {', '.join(unknown)}")

    rng = np.random.default_rng(SEED)
    names = list(CATEGORY_WEIGHTS)
    probabilities = np.array([CATEGORY_WEIGHTS[name] for name in names], dtype=float)
    probabilities = probabilities / probabilities.sum()
    categories = rng.choice(names, size=n, p=probabilities)

    start = pd.Timestamp("2025-01-01")
    end = pd.Timestamp("2026-10-31")
    span = (end - start).days
    day_offsets = rng.integers(0, span + 1, size=n)
    dates = start + pd.to_timedelta(day_offsets, unit="D")

    records: list[dict[str, object]] = []
    for index in range(n):
        category = str(categories[index])
        merchant, category, amount = _sample_merchant(rng, category)
        when = pd.Timestamp(dates[index])
        if category == "food" and when >= pd.Timestamp("2026-10-01"):
            amount = round(amount * 1.28, 2)
        if category == "transport" and when >= pd.Timestamp("2026-10-01"):
            amount = round(amount * 1.18, 2)
        records.append(
            {
                "date": when,
                "description": _render_description(rng, merchant, category),
                "amount": amount,
                "category": category,
            }
        )

    frame = pd.DataFrame.from_records(records, columns=_SCHEMA)
    duplicate_count = int(round(0.01 * n))
    if duplicate_count > 0:
        duplicate_index = rng.choice(len(frame), size=duplicate_count, replace=False)
        frame = pd.concat([frame, frame.iloc[duplicate_index]], ignore_index=True)

    missing_count = int(round(0.02 * n))
    if missing_count > 0:
        missing_index = rng.choice(len(frame), size=missing_count, replace=False)
        fields = np.array(_SCHEMA)
        for index in missing_index:
            field = str(fields[int(rng.integers(0, len(fields)))])
            frame.at[int(index), field] = np.nan

    frame = frame.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    return frame[_SCHEMA]


def load_public_csv(path: str | Path, column_map: dict[str, str]) -> pd.DataFrame:
    """Map an external bank or Kaggle CSV onto date, description, amount, category.

    ``column_map`` keys are column names in the file. Values must be
    ``date``, ``description``, ``amount``, and optionally ``category``.
    When the file has no category column, every row is labelled ``other``.
    """
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"No CSV at {source}")
    if not column_map:
        raise ValueError("column_map is empty")

    allowed = set(_SCHEMA)
    unexpected = sorted({value for value in column_map.values() if value not in allowed})
    if unexpected:
        raise ValueError(f"column_map has unknown targets: {', '.join(unexpected)}")
    required = {"date", "description", "amount"}
    if not required.issubset(set(column_map.values())):
        raise ValueError("column_map must cover date, description, and amount")

    frame = pd.read_csv(source)
    frame.columns = [str(column).strip() for column in frame.columns]
    missing = [column for column in column_map if column not in frame.columns]
    if missing:
        raise ValueError(f"Columns not found in file: {', '.join(missing)}")

    mapped = pd.DataFrame()
    for source_name, target_name in column_map.items():
        mapped[target_name] = frame[source_name]
    if "category" not in mapped.columns:
        mapped["category"] = "other"
    return mapped[_SCHEMA]


def main() -> None:
    """Write the synthetic transaction file and print a short profile."""
    ensure_dirs()
    frame = generate_transactions(6000)
    frame.to_csv(SYNTHETIC_CSV, index=False)
    labelled = frame.dropna()
    duplicate_rate = float(frame.duplicated().mean())
    missing_rows = float(frame.isna().any(axis=1).mean())
    print(f"Saved {len(frame)} rows to {SYNTHETIC_CSV}")
    print(labelled["category"].value_counts().to_string())
    print(f"Rows with a missing value: {missing_rows:.1%}")
    print(f"Exact duplicate rows: {duplicate_rate:.1%}")


if __name__ == "__main__":
    main()
