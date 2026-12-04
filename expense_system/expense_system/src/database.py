"""SQLite persistence for transactions and monthly budgets."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager

import pandas as pd
from sqlalchemy import Boolean, Float, Integer, String, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker
from sqlalchemy.pool import StaticPool

from config import CATEGORIES, sqlite_url
from src.preprocessing import clean_text

_engine = None
_Session: sessionmaker[Session] | None = None

_TX_COLUMNS = [
    "id",
    "date",
    "description",
    "clean_description",
    "amount",
    "category",
    "predicted_category",
    "confidence",
    "is_anomaly",
    "anomaly_score",
    "user_corrected",
    "source",
]


class Base(DeclarativeBase):
    """Declarative base for the expense tables."""


class Transaction(Base):
    """One bank or manual expense row."""

    __tablename__ = "transactions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    date: Mapped[str] = mapped_column(String, nullable=False)
    description: Mapped[str] = mapped_column(String, nullable=False)
    clean_description: Mapped[str] = mapped_column(String, nullable=False, default="")
    amount: Mapped[float] = mapped_column(Float, nullable=False)
    category: Mapped[str | None] = mapped_column(String, nullable=True)
    predicted_category: Mapped[str | None] = mapped_column(String, nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    is_anomaly: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    anomaly_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    user_corrected: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    source: Mapped[str] = mapped_column(String, nullable=False, default="manual")


class Budget(Base):
    """Monthly spend limit for one category."""

    __tablename__ = "budgets"

    category: Mapped[str] = mapped_column(String, primary_key=True)
    monthly_limit: Mapped[float] = mapped_column(Float, nullable=False)


def init_db(url: str | None = None) -> None:
    """Create tables on the given SQLite URL or the project database file.

    ``sqlite:///:memory:`` uses a static pool so every session shares one
    in-memory database. Tests pass that URL explicitly.
    """
    global _engine, _Session
    target = url or sqlite_url()
    arguments: dict = {"connect_args": {"check_same_thread": False}}
    if target == "sqlite:///:memory:":
        arguments["poolclass"] = StaticPool
    _engine = create_engine(target, **arguments)
    Base.metadata.create_all(_engine)
    _Session = sessionmaker(bind=_engine, expire_on_commit=False)


@contextmanager
def _session():
    """Yield a session, committing on success and rolling back on error."""
    if _Session is None:
        init_db()
    assert _Session is not None
    session = _Session()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def _date_str(value: object) -> str:
    """Normalise a date to YYYY-MM-DD."""
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        raise ValueError(f"Invalid date: {value}")
    return pd.Timestamp(parsed).strftime("%Y-%m-%d")


def _frame(rows: list[Transaction]) -> pd.DataFrame:
    """Convert ORM rows to a dataframe while the session is open."""
    if not rows:
        return pd.DataFrame(columns=_TX_COLUMNS)
    records = [{column: getattr(row, column) for column in _TX_COLUMNS} for row in rows]
    frame = pd.DataFrame.from_records(records, columns=_TX_COLUMNS)
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    return frame


def add_transaction(
    date: object,
    description: str,
    amount: float,
    category: str | None = None,
    predicted_category: str | None = None,
    confidence: float | None = None,
    is_anomaly: bool = False,
    anomaly_score: float = 0.0,
    user_corrected: bool = False,
    source: str = "manual",
    clean_description: str | None = None,
    id: int | None = None,
) -> int:
    """Insert one transaction and return its id."""
    if description is None or str(description).strip() == "":
        raise ValueError("Description is required")
    row = Transaction(
        date=_date_str(date),
        description=str(description),
        clean_description=clean_description if clean_description is not None else clean_text(str(description)),
        amount=round(abs(float(amount)), 2),
        category=category,
        predicted_category=predicted_category,
        confidence=None if confidence is None else float(confidence),
        is_anomaly=bool(is_anomaly),
        anomaly_score=float(anomaly_score),
        user_corrected=bool(user_corrected),
        source=source or "manual",
    )
    with _session() as session:
        session.add(row)
        session.flush()
        return int(row.id)


def add_many(rows: list[Mapping[str, object]] | list[dict]) -> int:
    """Insert many transactions. Unknown keys are ignored. Returns the count."""
    objects: list[Transaction] = []
    for raw in rows:
        description = str(raw.get("description", "")).strip()
        if not description:
            continue
        amount = raw.get("amount")
        if amount is None or pd.isna(amount):
            continue
        clean = raw.get("clean_description", raw.get("clean_desc"))
        objects.append(
            Transaction(
                date=_date_str(raw.get("date")),
                description=description,
                clean_description=str(clean) if clean else clean_text(description),
                amount=round(abs(float(amount)), 2),
                category=None if raw.get("category") is None or pd.isna(raw.get("category")) else str(raw.get("category")),
                predicted_category=(
                    None
                    if raw.get("predicted_category") is None or pd.isna(raw.get("predicted_category"))
                    else str(raw.get("predicted_category"))
                ),
                confidence=(
                    None
                    if raw.get("confidence") is None or pd.isna(raw.get("confidence"))
                    else float(raw.get("confidence"))
                ),
                is_anomaly=bool(raw.get("is_anomaly", False)),
                anomaly_score=float(raw.get("anomaly_score", 0.0) or 0.0),
                user_corrected=bool(raw.get("user_corrected", False)),
                source=str(raw.get("source") or "upload"),
            )
        )
    if not objects:
        return 0
    with _session() as session:
        session.add_all(objects)
        return len(objects)


def get_transactions(filters: dict | None = None) -> pd.DataFrame:
    """Return transactions, optionally filtered by category, flags, source, or dates."""
    filters = filters or {}
    with _session() as session:
        statement = select(Transaction)
        if filters.get("category"):
            statement = statement.where(Transaction.category == str(filters["category"]))
        if "is_anomaly" in filters and filters["is_anomaly"] is not None:
            statement = statement.where(Transaction.is_anomaly == bool(filters["is_anomaly"]))
        if "user_corrected" in filters and filters["user_corrected"] is not None:
            statement = statement.where(Transaction.user_corrected == bool(filters["user_corrected"]))
        if filters.get("source"):
            statement = statement.where(Transaction.source == str(filters["source"]))
        if filters.get("date_from"):
            statement = statement.where(Transaction.date >= _date_str(filters["date_from"]))
        if filters.get("date_to"):
            statement = statement.where(Transaction.date <= _date_str(filters["date_to"]))
        statement = statement.order_by(Transaction.date, Transaction.id)
        rows = list(session.scalars(statement).all())
        return _frame(rows)


def update_category(id: int, new_category: str) -> bool:
    """Set the accepted category and mark the row as user-corrected."""
    if new_category not in CATEGORIES:
        raise ValueError(f"Unknown category: {new_category}")
    with _session() as session:
        row = session.get(Transaction, int(id))
        if row is None:
            return False
        row.category = new_category
        row.user_corrected = True
        return True


def delete_transaction(id: int) -> bool:
    """Delete one transaction. Returns False when the id does not exist."""
    with _session() as session:
        row = session.get(Transaction, int(id))
        if row is None:
            return False
        session.delete(row)
        return True


def clear_transactions() -> int:
    """Delete every transaction and return how many were removed."""
    with _session() as session:
        rows = list(session.scalars(select(Transaction)).all())
        count = len(rows)
        for row in rows:
            session.delete(row)
        return count


def update_anomalies(records: list[tuple[int, bool, float]]) -> None:
    """Write anomaly flags and scores for existing ids."""
    with _session() as session:
        for transaction_id, flag, score in records:
            row = session.get(Transaction, int(transaction_id))
            if row is None:
                continue
            row.is_anomaly = bool(flag)
            row.anomaly_score = float(score)


def update_source(id: int, source: str) -> bool:
    """Change the source label, used when a user confirms an anomaly."""
    with _session() as session:
        row = session.get(Transaction, int(id))
        if row is None:
            return False
        row.source = source
        return True


def set_budget(category: str, monthly_limit: float) -> None:
    """Create or replace the monthly limit for a category."""
    if category not in CATEGORIES:
        raise ValueError(f"Unknown category: {category}")
    if monthly_limit < 0:
        raise ValueError("Budget limit cannot be negative")
    with _session() as session:
        row = session.get(Budget, category)
        if row is None:
            session.add(Budget(category=category, monthly_limit=float(monthly_limit)))
        else:
            row.monthly_limit = float(monthly_limit)


def get_budgets() -> pd.DataFrame:
    """Return every saved budget."""
    with _session() as session:
        rows = list(session.scalars(select(Budget).order_by(Budget.category)).all())
        if not rows:
            return pd.DataFrame(columns=["category", "monthly_limit"])
        return pd.DataFrame(
            [{"category": row.category, "monthly_limit": float(row.monthly_limit)} for row in rows]
        )


def get_corrected_rows() -> pd.DataFrame:
    """Return transactions a user has corrected. These are retraining labels."""
    return get_transactions({"user_corrected": True})
