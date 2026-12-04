"""Paths, seeds, categories, and decision thresholds."""

from __future__ import annotations

from pathlib import Path

SEED: int = 42

CATEGORIES: list[str] = [
    "food",
    "transport",
    "utilities",
    "shopping",
    "health",
    "education",
    "entertainment",
    "rent",
    "other",
]

# Unambiguous merchant keywords. Amazon and Tesco are intentionally absent
# because the generator uses them for more than one category.
MERCHANT_RULES: dict[str, str] = {
    "starbucks": "food",
    "starbx": "food",
    "mcdonalds": "food",
    "greggs": "food",
    "deliveroo": "food",
    "nandos": "food",
    "lidl": "food",
    "aldi": "food",
    "asda": "food",
    "sainsburys": "food",
    "uber": "transport",
    "tfl": "transport",
    "trainline": "transport",
    "shell": "transport",
    "national rail": "transport",
    "british gas": "utilities",
    "thames water": "utilities",
    "edf energy": "utilities",
    "vodafone": "utilities",
    "netflix": "entertainment",
    "spotify": "entertainment",
    "cineworld": "entertainment",
    "steam": "entertainment",
    "ticketmaster": "entertainment",
    "landlord": "rent",
    "rent": "rent",
    "boots": "health",
    "specsavers": "health",
    "pharmacy": "health",
    "udemy": "education",
    "coursera": "education",
    "waterstones": "education",
    "argos": "shopping",
    "ikea": "shopping",
    "primark": "shopping",
    "asos": "shopping",
}

Z_THRESHOLD: float = 3.0
CONFIDENCE_THRESHOLD: float = 0.6
ISO_CONTAMINATION: float = 0.02
FIGURE_DPI: int = 300

ROOT: Path = Path(__file__).resolve().parent
DATA_DIR: Path = ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"
SYNTHETIC_DIR: Path = DATA_DIR / "synthetic"
MODELS_DIR: Path = ROOT / "models"
REPORTS_DIR: Path = ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"

DB_PATH: Path = DATA_DIR / "expenses.db"
SYNTHETIC_CSV: Path = SYNTHETIC_DIR / "transactions.csv"
EXPERIMENT_LOG: Path = REPORTS_DIR / "experiment_log.csv"
ANOMALY_RESULTS: Path = REPORTS_DIR / "anomaly_results.csv"
MODEL_COMPARISON: Path = REPORTS_DIR / "model_comparison.csv"
ERROR_ANALYSIS: Path = REPORTS_DIR / "error_analysis.csv"
CLASSIFICATION_REPORT: Path = REPORTS_DIR / "test_classification_report.txt"

UPLOAD_COLUMNS: list[str] = ["date", "description", "amount"]
RAW_COLUMNS: list[str] = ["date", "description", "amount", "category"]


def ensure_dirs() -> None:
    """Create the data, model, and report directories if they are missing."""
    for path in (RAW_DIR, PROCESSED_DIR, SYNTHETIC_DIR, MODELS_DIR, FIGURES_DIR):
        path.mkdir(parents=True, exist_ok=True)


def sqlite_url(path: Path | None = None) -> str:
    """Build a SQLAlchemy SQLite URL for the local expense database."""
    target = path or DB_PATH
    return f"sqlite:///{target.as_posix()}"


ensure_dirs()
