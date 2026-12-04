"""Streamlit dashboard for the Intelligent Expense Management System.

Run from the project root with: ``streamlit run app/app.py``
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from config import CATEGORIES, CONFIDENCE_THRESHOLD  # noqa: E402
from src import database as db  # noqa: E402
from src.anomaly import detect_anomalies  # noqa: E402
from src.data_generation import generate_transactions  # noqa: E402
from src.explain import explain_prediction  # noqa: E402
from src.insights import generate_insights, merchant_name  # noqa: E402
from src.model_utils import latest_version, load_meta, load_model, predict_frame  # noqa: E402
from src.preprocessing import validate_upload  # noqa: E402

PALETTE = ["#3D5A80", "#EE6C4D", "#98C1D9", "#2A9D8F", "#E9C46A", "#8E7DBE", "#F4A261", "#6D6875", "#A8DADC"]
CATEGORY_COLOURS = {name: PALETTE[index % len(PALETTE)] for index, name in enumerate(CATEGORIES)}
OVER_BUDGET = "#D1495B"
UNDER_BUDGET = "#3D5A80"
LIMIT_COLOUR = "#C9CED6"
CONFIRMED = "|confirmed"
DISMISSED = "|dismissed"

st.set_page_config(page_title="Expense Manager", page_icon="£", layout="wide")


# ---------------------------------------------------------------- resources
@st.cache_resource
def _init_database() -> bool:
    """Create the SQLite tables once per server process."""
    db.init_db()
    return True


@st.cache_resource
def _get_bundle(version: int | None) -> dict | None:
    """Load a saved model bundle. The version argument busts the cache."""
    return load_model(version)


@st.cache_data(show_spinner=False)
def _explain(version: int | None, description: str, amount: float, when: str) -> list[tuple[str, float]]:
    """Cached explanation for one transaction."""
    bundle = _get_bundle(version)
    if bundle is None:
        return []
    return explain_prediction(bundle, description, amount, date=when)


def _money(value: float) -> str:
    """Format a pound amount."""
    return f"£{value:,.2f}"


def _flash(kind: str, text: str) -> None:
    """Queue a message that survives the next rerun."""
    st.session_state["flash"] = (kind, text)


# ---------------------------------------------------------------- data logic
def _keys(frame: pd.DataFrame) -> pd.Series:
    """Identify a transaction by date, description, and amount."""
    dates = pd.to_datetime(frame["date"]).dt.strftime("%Y-%m-%d")
    return dates + "|" + frame["description"].astype(str).str.strip() + "|" + frame["amount"].astype(float).map("{:.2f}".format)


def refresh_anomalies() -> None:
    """Re-run both detectors on every stored transaction, keeping user decisions."""
    frame = db.get_transactions()
    if frame.empty:
        return
    frame["category"] = frame["category"].fillna(frame["predicted_category"]).fillna("other")
    scored = detect_anomalies(frame)
    source = frame["source"].astype(str)
    flags = scored["is_anomaly"].to_numpy(dtype=bool)
    flags = flags & ~source.str.contains(DISMISSED, regex=False).to_numpy()
    flags = flags | source.str.contains(CONFIRMED, regex=False).to_numpy()
    db.update_anomalies(
        [(int(i), bool(f), float(s)) for i, f, s in zip(frame["id"], flags, scored["anomaly_score"])]
    )


def import_transactions(raw: pd.DataFrame, source: str) -> tuple[int, int]:
    """Predict categories for ``raw`` and store new rows. Returns (imported, skipped)."""
    bundle = _get_bundle(latest_version())
    if bundle is None:
        raise RuntimeError("No trained model. Run `python -m src.train` first.")
    predicted = predict_frame(bundle, raw)
    if predicted.empty:
        return 0, len(raw)
    existing = db.get_transactions()
    known = set(_keys(existing)) if not existing.empty else set()
    fresh = predicted[~_keys(predicted).isin(known)].copy()
    fresh["category"] = fresh["predicted_category"]
    fresh["source"] = source
    imported = db.add_many(fresh.to_dict("records"))
    refresh_anomalies()
    return imported, len(raw) - imported


def _base_source(source: str) -> str:
    """Strip the review marker from a source label."""
    return str(source).split("|")[0]


def _confirm_anomaly(transaction_id: int, source: str) -> None:
    """Callback: the user agrees the transaction is unusual."""
    db.update_source(transaction_id, _base_source(source) + CONFIRMED)


def _dismiss_anomaly(transaction_id: int, source: str, score: float) -> None:
    """Callback: the user says the transaction is fine."""
    db.update_anomalies([(transaction_id, False, score)])
    db.update_source(transaction_id, _base_source(source) + DISMISSED)


def explain_widget(row: pd.Series, key: str, version: int | None) -> None:
    """Expander with the top words behind a prediction."""
    label = row["predicted_category"] if pd.notna(row["predicted_category"]) else row["category"]
    with st.expander(f"Explain: {row['description']} (model said {label})"):
        if st.checkbox("Show top words", key=f"explain_{key}"):
            pairs = _explain(version, str(row["description"]), float(row["amount"]), str(row["date"].date()))
            if pairs:
                table = pd.DataFrame(pairs, columns=["word or feature", "weight"])
                st.dataframe(table, hide_index=True, width="stretch")
            else:
                st.write("No explanation available for this description.")


# ---------------------------------------------------------------- start up
_init_database()
version = latest_version()
bundle = _get_bundle(version)

st.title("Intelligent Expense Manager")
if "flash" in st.session_state:
    kind, text = st.session_state.pop("flash")
    getattr(st, kind)(text)

if bundle is None:
    st.error("No trained model found. Run `python -m src.data_generation` then `python -m src.train`, and reload.")
    st.stop()

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    meta = load_meta(version) or {}
    test_f1 = (meta.get("metrics", {}).get("test", {}) or {}).get("f1_macro")
    st.caption(
        f"Model v{version}: {bundle.get('model_name', 'unknown')}"
        + (f" | test macro-F1 {test_f1:.3f}" if test_f1 is not None else "")
    )

    st.header("Upload transactions")
    uploaded = st.file_uploader("CSV with date, description, amount", type=["csv"])
    if uploaded is not None:
        try:
            upload_frame = pd.read_csv(uploaded)
        except Exception as error:  # empty or unreadable file
            st.error(f"Could not read the file: {error}")
        else:
            ok, message = validate_upload(upload_frame)
            if not ok:
                st.error(message)
            else:
                st.success(message)
                if st.button("Import and categorise", type="primary"):
                    imported, skipped = import_transactions(upload_frame, "upload")
                    _flash("success", f"Imported {imported} transaction(s); skipped {skipped} duplicate or invalid row(s).")
                    st.rerun()

    if st.button("Load demo data"):
        demo = generate_transactions(2000).dropna()[["date", "description", "amount"]]
        imported, skipped = import_transactions(demo, "demo")
        _flash("success", f"Loaded {imported} demo transactions (skipped {skipped}).")
        st.rerun()

    st.header("Add an expense")
    entry_date = st.date_input("Date", value=date.today())
    entry_description = st.text_input("Description", placeholder="e.g. STARBX LONDON 12345")
    entry_amount = st.number_input("Amount (£)", min_value=0.0, value=0.0, step=1.0, format="%.2f")
    predicted_label, predicted_confidence = None, 0.0
    if entry_description.strip() and entry_amount > 0:
        preview = predict_frame(
            bundle, pd.DataFrame([{"date": entry_date, "description": entry_description, "amount": entry_amount}])
        )
        if preview.empty:
            st.warning("That description has no readable text.")
        else:
            predicted_label = str(preview["predicted_category"].iloc[0])
            predicted_confidence = float(preview["confidence"].iloc[0])
            st.info(f"Predicted: **{predicted_label}** ({predicted_confidence:.0%} confidence)")
    chosen = st.selectbox(
        "Category (override if needed)",
        CATEGORIES,
        index=CATEGORIES.index(predicted_label) if predicted_label in CATEGORIES else 0,
        disabled=predicted_label is None,
    )
    if st.button("Add expense", disabled=predicted_label is None):
        db.add_transaction(
            entry_date,
            entry_description,
            entry_amount,
            category=chosen,
            predicted_category=predicted_label,
            confidence=predicted_confidence,
            user_corrected=chosen != predicted_label,
            source="manual",
        )
        refresh_anomalies()
        _flash("success", "Expense added.")
        st.rerun()

    st.header("Monthly budgets (£)")
    saved_budgets = db.get_budgets()
    current_limits = dict(zip(saved_budgets["category"], saved_budgets["monthly_limit"])) if not saved_budgets.empty else {}
    with st.expander("Set budgets", expanded=False):
        new_limits = {
            name: st.number_input(name.capitalize(), min_value=0.0, value=float(current_limits.get(name, 0.0)), step=10.0, key=f"budget_{name}")
            for name in CATEGORIES
        }
        if st.button("Save budgets"):
            for name, limit in new_limits.items():
                db.set_budget(name, limit)
            _flash("success", "Budgets saved.")
            st.rerun()

    st.header("Data")
    if st.checkbox("I want to delete all transactions"):
        if st.button("Delete everything"):
            removed = db.clear_transactions()
            _flash("warning", f"Deleted {removed} transaction(s).")
            st.rerun()

# ---------------------------------------------------------------- main page
transactions = db.get_transactions()
if transactions.empty:
    st.info("No transactions yet. Upload a CSV, add an expense, or click **Load demo data** in the sidebar.")
    st.stop()

transactions["category"] = transactions["category"].fillna(transactions["predicted_category"]).fillna("other")
transactions["month"] = transactions["date"].dt.to_period("M")
months = sorted(transactions["month"].dropna().unique(), reverse=True)
choice = st.selectbox("Period", ["All time"] + [str(m) for m in months])
focus_month = pd.Period(choice) if choice != "All time" else months[0]
view = transactions if choice == "All time" else transactions[transactions["month"] == focus_month]

low_mask = view["confidence"].notna() & (view["confidence"] < CONFIDENCE_THRESHOLD) & ~view["user_corrected"]
pending_mask = view["is_anomaly"] & ~view["source"].astype(str).str.contains(CONFIRMED, regex=False)

columns = st.columns(4)
columns[0].metric("Total spent", _money(float(view["amount"].sum())))
columns[1].metric("Transactions", f"{len(view):,}")
columns[2].metric("Anomalies", int(view["is_anomaly"].sum()), help="Flagged by z-score or Isolation Forest")
columns[3].metric("Low-confidence predictions", int(low_mask.sum()), help=f"Confidence below {CONFIDENCE_THRESHOLD:.0%}, not yet reviewed")

st.subheader("Insights")
for line in generate_insights(transactions, db.get_budgets(), focus_month):
    st.markdown(f"- {line}")

left, right = st.columns(2)
with left:
    st.subheader("Spending by category")
    by_category = view.groupby("category", as_index=False)["amount"].sum()
    figure = px.pie(by_category, names="category", values="amount", hole=0.45, color="category", color_discrete_map=CATEGORY_COLOURS)
    figure.update_traces(textinfo="percent+label")
    figure.update_layout(showlegend=False, margin=dict(t=10, b=10, l=10, r=10))
    st.plotly_chart(figure, width="stretch")
with right:
    st.subheader("Monthly trend")
    trend = transactions.groupby("month", as_index=False)["amount"].sum()
    trend["month"] = trend["month"].astype(str)
    figure = px.line(trend, x="month", y="amount", markers=True, labels={"month": "Month", "amount": "Spent (£)"})
    figure.update_traces(line_color=UNDER_BUDGET)
    figure.update_layout(margin=dict(t=10, b=10, l=10, r=10))
    st.plotly_chart(figure, width="stretch")

left, right = st.columns(2)
with left:
    st.subheader(f"Budget vs actual ({focus_month})")
    budgets = db.get_budgets()
    budgets = budgets[budgets["monthly_limit"] > 0] if not budgets.empty else budgets
    if budgets.empty:
        st.info("Set monthly budgets in the sidebar to see this chart.")
    else:
        spent = transactions[transactions["month"] == focus_month].groupby("category")["amount"].sum()
        budgets = budgets.assign(actual=budgets["category"].map(spent).fillna(0.0))
        figure = go.Figure()
        figure.add_bar(x=budgets["category"], y=budgets["monthly_limit"], name="Budget", marker_color=LIMIT_COLOUR)
        figure.add_bar(
            x=budgets["category"],
            y=budgets["actual"],
            name="Actual",
            marker_color=[OVER_BUDGET if a > l else UNDER_BUDGET for a, l in zip(budgets["actual"], budgets["monthly_limit"])],
        )
        figure.update_layout(barmode="group", yaxis_title="£", margin=dict(t=10, b=10, l=10, r=10))
        st.plotly_chart(figure, width="stretch")
        st.caption("Red bars mean the category is over budget.")
with right:
    st.subheader("Top 10 merchants")
    merchants = view.assign(merchant=view["clean_description"].map(merchant_name))
    top = merchants.groupby("merchant", as_index=False)["amount"].sum().nlargest(10, "amount").sort_values("amount")
    figure = px.bar(top, x="amount", y="merchant", orientation="h", labels={"amount": "Spent (£)", "merchant": ""})
    figure.update_traces(marker_color=UNDER_BUDGET)
    figure.update_layout(margin=dict(t=10, b=10, l=10, r=10))
    st.plotly_chart(figure, width="stretch")

# ---- flagged transactions
st.subheader("Flagged transactions")
flagged = view[pending_mask].sort_values("anomaly_score", ascending=False).head(10)
if flagged.empty:
    st.success("No unusual transactions waiting for review.")
else:
    st.caption(f"Showing {len(flagged)} of {int(pending_mask.sum())}, highest score first.")
    header = st.columns([1.2, 3, 1.2, 1.4, 1, 1.2, 1.5])
    for cell, title in zip(header, ["Date", "Description", "Amount", "Category", "Score", "", ""]):
        cell.markdown(f"**{title}**")
    for _, row in flagged.iterrows():
        cells = st.columns([1.2, 3, 1.2, 1.4, 1, 1.2, 1.5])
        cells[0].write(str(row["date"].date()))
        cells[1].write(row["description"])
        cells[2].write(_money(row["amount"]))
        cells[3].write(row["category"])
        cells[4].write(f"{row['anomaly_score']:.2f}")
        cells[5].button("Confirm", key=f"confirm_{row['id']}", on_click=_confirm_anomaly, args=(int(row["id"]), row["source"]))
        cells[6].button("Not an issue", key=f"dismiss_{row['id']}", on_click=_dismiss_anomaly, args=(int(row["id"]), row["source"], float(row["anomaly_score"])))
        explain_widget(row, f"flag_{row['id']}", version)

# ---- low-confidence review
st.subheader("Review low-confidence predictions")
review = view[low_mask].sort_values("confidence").head(50)
if review.empty:
    st.success("Nothing to review. Every prediction is confident or already checked.")
else:
    editor_source = pd.DataFrame(
        {
            "id": review["id"].astype(int),
            "date": review["date"].dt.strftime("%Y-%m-%d"),
            "description": review["description"],
            "amount": review["amount"],
            "model_guess": review["predicted_category"],
            "confidence": review["confidence"],
            "category": review["category"],
            "confirm": False,
        }
    ).reset_index(drop=True)
    edited = st.data_editor(
        editor_source,
        hide_index=True,
        width="stretch",
        key=f"review_editor_{st.session_state.get('review_round', 0)}",
        disabled=["id", "date", "description", "amount", "model_guess", "confidence"],
        column_config={
            "category": st.column_config.SelectboxColumn("Category", options=CATEGORIES, required=True),
            "confirm": st.column_config.CheckboxColumn("Confirm as is"),
            "amount": st.column_config.NumberColumn("Amount", format="£%.2f"),
            "confidence": st.column_config.ProgressColumn("Confidence", min_value=0.0, max_value=1.0, format="%.2f"),
        },
    )
    if st.button("Save corrections", type="primary"):
        changed = edited[(edited["category"] != editor_source["category"]) | edited["confirm"]]
        for _, row in changed.iterrows():
            db.update_category(int(row["id"]), str(row["category"]))
        st.session_state["review_round"] = st.session_state.get("review_round", 0) + 1
        refresh_anomalies()
        _flash("success", f"Saved {len(changed)} reviewed transaction(s).")
        st.rerun()
    st.caption("Change the category, or tick Confirm, then save. Saved rows are used when you retrain.")
    for _, row in review.head(5).iterrows():
        explain_widget(row, f"review_{row['id']}", version)

# ---- retraining
st.subheader("Model")
corrected_count = len(db.get_corrected_rows())
info_left, info_right = st.columns([2, 3])
with info_left:
    st.write(f"Current model: **v{version}** ({bundle.get('model_name')})")
    st.write(f"Corrected rows available: **{corrected_count}**")
    if st.button("Retrain model"):
        from src.retrain import retrain

        with st.spinner("Retraining on the original data plus your corrections..."):
            outcome = retrain()
        st.session_state["retrain_outcome"] = outcome
        _get_bundle.clear()
        _explain.clear()
        st.rerun()
with info_right:
    outcome = st.session_state.get("retrain_outcome")
    if outcome:
        first, second = st.columns(2)
        first.metric("Old macro-F1", f"{outcome['old_f1']:.3f}")
        second.metric("New macro-F1", f"{outcome['new_f1']:.3f}", delta=f"{outcome['new_f1'] - outcome['old_f1']:+.3f}")
        (st.success if outcome["saved"] else st.warning)(outcome["message"])
