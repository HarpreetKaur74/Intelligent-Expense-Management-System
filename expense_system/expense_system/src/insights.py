"""Merchant normalisation and rule-based spending insights for the dashboard."""

from __future__ import annotations

import difflib
import re

import pandas as pd

from config import CONFIDENCE_THRESHOLD, MERCHANT_RULES
from src.data_generation import ABBREVIATIONS, CATEGORY_MERCHANTS

CHANGE_THRESHOLD = 0.15
NEAR_BUDGET = 0.9

_ALIASES: dict[str, str] = {
    "amzn": "amazon",
    "amzn mktp": "amazon",
    "sbx": "starbucks",
    "starbx": "starbucks",
    "mcd": "mcdonalds",
    "sains": "sainsburys",
    "nat rail": "national rail",
    "brit gas": "british gas",
    "thames wtr": "thames water",
    "edf": "edf energy",
    "tktmaster": "ticketmaster",
    "dlvroo": "deliveroo",
}
for _canonical, _options in ABBREVIATIONS.items():
    for _option in _options:
        _ALIASES.setdefault(re.sub(r"[^a-z\s]+", " ", _option.lower()).strip(), _canonical)

_KNOWN: list[str] = sorted(
    {name for merchants in CATEGORY_MERCHANTS.values() for name, _ in merchants} | set(MERCHANT_RULES),
    key=len,
    reverse=True,
)
_STOP_WORDS = {
    "pos", "card", "visa", "debit", "payment", "sumup", "ref", "london", "manchester",
    "birmingham", "leeds", "bristol", "glasgow", "marketplace", "order", "retail",
}


def merchant_name(clean_text: str) -> str:
    """Best-effort merchant name from a cleaned description.

    Order: alias table, known merchant keywords, a fuzzy match to catch
    typos, then the first meaningful words as a last resort.
    """
    text = str(clean_text or "").strip()
    if not text:
        return "Unknown"
    for alias in sorted(_ALIASES, key=len, reverse=True):
        if re.search(rf"\b{re.escape(alias)}\b", text):
            return _ALIASES[alias].title()
    for name in _KNOWN:
        if re.search(rf"\b{re.escape(name)}\b", text):
            return name.title()
    tokens = [token for token in text.split() if token not in _STOP_WORDS]
    for token in tokens:
        close = difflib.get_close_matches(token, _KNOWN + list(_ALIASES), n=1, cutoff=0.8)
        if close:
            return _ALIASES.get(close[0], close[0]).title()
    return " ".join(tokens[:2]).title() if tokens else "Unknown"


def _money(value: float) -> str:
    """Format a pound amount."""
    return f"£{value:,.0f}"


def month_totals(df: pd.DataFrame, month: pd.Period) -> dict[str, float]:
    """Spend per category inside one calendar month."""
    periods = pd.to_datetime(df["date"]).dt.to_period("M")
    subset = df[periods == month]
    return {str(key): float(value) for key, value in subset.groupby("category")["amount"].sum().items()}


def generate_insights(
    df: pd.DataFrame,
    budgets: pd.DataFrame | None = None,
    month: pd.Period | None = None,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
) -> list[str]:
    """Return plain-English insights from rules, most important first.

    ``df`` needs date, amount, and category. Columns ``is_anomaly``,
    ``source``, ``confidence``, and ``user_corrected`` are used when present.
    """
    if df is None or df.empty:
        return ["No transactions yet. Upload a CSV or add an expense to see insights."]

    frame = df.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame = frame.dropna(subset=["date"])
    if frame.empty:
        return ["No transactions with a valid date."]
    if month is None:
        month = frame["date"].dt.to_period("M").max()

    insights: list[str] = []

    if "is_anomaly" in frame.columns:
        flagged = frame[frame["is_anomaly"].astype(bool)]
        if "source" in flagged.columns:
            flagged = flagged[~flagged["source"].astype(str).str.contains("|confirmed", regex=False)]
        if len(flagged):
            noun = "transaction needs" if len(flagged) == 1 else "transactions need"
            insights.append(f"{len(flagged)} unusual {noun} review.")

    if "confidence" in frame.columns:
        low = frame["confidence"].notna() & (frame["confidence"] < confidence_threshold)
        if "user_corrected" in frame.columns:
            low &= ~frame["user_corrected"].astype(bool)
        if int(low.sum()):
            insights.append(f"{int(low.sum())} predicted categories have low confidence and need a quick check.")

    current = month_totals(frame, month)
    previous = month_totals(frame, month - 1)

    if budgets is not None and not budgets.empty:
        for _, budget in budgets.iterrows():
            category, limit = str(budget["category"]), float(budget["monthly_limit"])
            spent = current.get(category, 0.0)
            if limit <= 0:
                continue
            if spent > limit:
                insights.append(
                    f"You exceeded your {category} budget by {_money(spent - limit)} in {month} "
                    f"({_money(spent)} of {_money(limit)})."
                )
            elif spent >= NEAR_BUDGET * limit:
                insights.append(f"You have used {spent / limit:.0%} of your {category} budget in {month}.")

    changes: list[tuple[float, str]] = []
    for category, spent in current.items():
        before = previous.get(category, 0.0)
        if before <= 0:
            continue
        change = (spent - before) / before
        if abs(change) >= CHANGE_THRESHOLD:
            direction = "up" if change > 0 else "down"
            changes.append(
                (
                    abs(change),
                    f"{category.capitalize()} spending is {direction} {abs(change):.0%} vs last month "
                    f"({_money(before)} to {_money(spent)}).",
                )
            )
    changes.sort(key=lambda item: item[0], reverse=True)
    insights.extend(text for _, text in changes[:3])

    total = sum(current.values())
    if total > 0:
        top_category, top_value = max(current.items(), key=lambda item: item[1])
        insights.append(f"{top_category.capitalize()} is your biggest spend in {month}: {top_value / total:.0%} of {_money(total)}.")

    return insights or ["Nothing unusual this month."]
