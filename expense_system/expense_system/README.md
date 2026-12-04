# Intelligent Expense Management System

Automated financial categorisation and spending analysis. The system reads bank transactions, predicts the spending category with machine learning, flags unusual transactions, learns from user corrections, and shows everything in an interactive Streamlit dashboard.

## 1. Setup

Requires Python 3.10 or newer.

```bash
cd expense_system
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1           # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Optional: `pip install lightgbm` adds a fifth model to the comparison automatically.

## 2. Run everything (always from the project root)

```bash
# 1. Generate 6,000 messy synthetic transactions -> data/synthetic/transactions.csv
python -m src.data_generation

# 2. Train, tune, compare, and save the best model
python -m src.train            # full search, 5-fold CV (roughly 5-20 min depending on CPU cores)
python -m src.train --fast     # quick smoke run, 3-fold CV, smaller grids

# 3. Evaluate the anomaly detectors on injected anomalies
python -m src.anomaly

# 4. Run the tests
python -m pytest

# 5. Start the dashboard 
python -m  streamlit run app/app.py
```

Optional: `python -m src.retrain` retrains from the command line using corrections saved in the database.

### What each step produces

| Command | Output |
|---|---|
| `src.data_generation` | `data/synthetic/transactions.csv` and a short profile in the terminal |
| `src.train` | `models/model_v{n}.joblib` and `.json`, `data/processed/{train,validation,test}.csv`, rows appended to `reports/experiment_log.csv`, `reports/model_comparison.csv`, `reports/test_classification_report.txt`, `reports/error_analysis.csv`, figures in `reports/figures/` (300 dpi) |
| `src.anomaly` | `reports/anomaly_results.csv` (z-score vs Isolation Forest vs combined) |
| `pytest` | All tests pass |
| `streamlit run app/app.py` | Dashboard at http://localhost:8501 |

## 3. Using the dashboard

1. Click **Load demo data** in the sidebar (or upload a CSV with `date`, `description`, `amount` columns). The demo data is generated separately from the training data, so predictions are genuinely unseen.
2. Look at the KPI cards, charts, and automatically generated insights.
3. Set monthly budgets in the sidebar to see the budget-vs-actual chart (red bars are over budget).
4. Use **Confirm** or **Not an issue** on flagged transactions.
5. In **Review low-confidence predictions**, change categories (or tick *Confirm as is*) and press **Save corrections**.
6. Press **Retrain model**. The new model is saved only if its test macro-F1 is not worse than the current one; the old and new scores are shown.

## 4. How it works

- **Cleaning**: `clean_text` lower-cases, removes digits and symbols, and collapses spaces. `prepare` drops duplicates and broken rows and adds `clean_desc`, `log_amount`, `day_of_week`, `month`, and `merchant_freq`.
- **Features**: TF-IDF word n-grams (1-2) and character n-grams (3-5) on the description plus scaled numeric columns, all inside sklearn `Pipeline`s so nothing leaks. `merchant_freq` is counted on the training split only.
- **Models**: Logistic Regression, Multinomial Naive Bayes (TF-IDF only), Random Forest, and Gradient Boosting (scikit-learn's `HistGradientBoostingClassifier`, which is much faster on laptops), plus LightGBM if installed. Each is tuned with `StratifiedKFold(5)` and `scoring="f1_macro"`.
- **Hybrid model**: a rule layer (whole-word merchant keywords from `config.MERCHANT_RULES`) decides first; the best ML model handles everything else. It is compared with pure ML.
- **Selection**: best model by validation macro-F1; the test set is scored once.
- **Anomalies**: within-category z-score (threshold 3) combined with Isolation Forest on amount, z-score, and merchant frequency. A row is anomalous when either flags it.
- **Explanations**: logistic regression coefficients, Naive Bayes log-ratios, SHAP for tree models, and word-occlusion as a universal fallback.
- **Retraining**: original training data plus corrected rows, evaluated on the same held-out test set. Corrected rows that also appear in the test set are excluded to avoid leakage.

## 5. Project structure

```
expense_system/
  config.py                 paths, seed, categories, thresholds, merchant rules
  requirements.txt
  pytest.ini
  README.md
  data/{raw,processed,synthetic}/
  models/                   model_v{n}.joblib + model_v{n}.json
  reports/                  experiment_log.csv, model_comparison.csv, anomaly_results.csv, ...
  reports/figures/
  src/
    data_generation.py      synthetic data and public CSV loader
    preprocessing.py        cleaning, preparation, upload validation
    features.py             TF-IDF + scaler preprocessors, rule matching
    model_utils.py          hybrid classifier, model versioning, prediction helper
    train.py                tuning, comparison, selection, saving
    evaluate.py             metrics, error analysis, figures
    anomaly.py              z-score, Isolation Forest, injection, evaluation
    database.py             SQLAlchemy + SQLite
    explain.py              top words behind a prediction
    retrain.py              retrain with corrections, save only if not worse
    insights.py             merchant names and rule-based insights
  app/app.py                Streamlit dashboard
  tests/                    test_preprocessing, test_model, test_anomaly, test_database
```

## 6. Notes and limitations

- All data is synthetic. No personal data is used.
- Duplicate charges injected for anomaly evaluation have normal amounts, so amount-based detectors catch them poorly. The results table shows this honestly.
- The synthetic data is generated by rules, so scores are optimistic compared with real bank data. Use `load_public_csv` in `src/data_generation.py` to map a public dataset onto the same schema.
- The SQLite database lives at `data/expenses.db`. Delete it to start fresh.
