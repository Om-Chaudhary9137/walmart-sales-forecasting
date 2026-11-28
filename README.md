# 🛒 Walmart Enterprise Weekly Store Sales Forecasting & Explainability

![Python](https://shields.io)
![LightGBM](https://shields.io)
![FastAPI](https://shields.io)
![Streamlit](https://shields.io)
![SHAP](https://shields.io)

An end-to-end, **leakage-free Machine Learning forecasting system** predicting weekly department-level demand across **45 Walmart stores and 81 departments** (421,570 panel records). Built with modular Scikit-Learn pipelines, Optuna Bayesian optimization, SHAP explainability, a decoupled **FastAPI** microservice, and interactive **Streamlit** & **Plotly Dash (DBC)** dashboards.

---

## 🎯 Business Problem & Evaluation Metric

Retail inventory planning requires balancing two asymmetric costs:

- **Under-forecasting (Stockouts):** Direct lost revenue and poor customer experience.
- **Over-forecasting (Overstocking):** Excess storage overhead and spoilage for perishable goods.

Because demand surges sharply during major US retail holidays (**Super Bowl, Labor Day, Thanksgiving, Christmas**), models are evaluated using Walmart's official **Weighted Mean Absolute Error (WMAE)**, assigning a **5x penalty weight** to holiday weeks:

\[\text{WMAE} = \frac{1}{\sum w_i} \sum_{i=1}^{n} w_i \vert{}y_i - \hat{y}_i\vert{}, \quad w_i = \begin{cases} 5 & \text{if Holiday Week} \\ 1 & \text{if Regular Week} \end{cases}\]

---

## 📊 Benchmark Progression & Final Unseen Results

Using a strict **chronological train/validation split** (reserving the final **28 future weeks** as an unseen lockbox) and **expanding-window temporal cross-validation** inside the training period:

| Model / Experiment Stage | Evaluation Strategy | WMAE (\$) | Error Reduction vs Baseline |
| :--- | :--- | :---: | :---: |
| `01_Baseline_Mean` (Dummy) | Temporal CV (3 Folds) | \$15,640.90 | — |
| `02_Baseline_Ridge` (Scaled) | Temporal CV (3 Folds) | \$14,945.53 | +4.4% |
| `03_HistGradientBoosting` | Temporal CV (3 Folds) | \$3,444.65 | +78.0% |
| `05_LightGBM` (Default) | Temporal CV (3 Folds) | \$3,154.62 | +79.8% |
| `04_XGBoost` (Default) | Temporal CV (3 Folds) | \$2,804.92 | +82.1% |
| **Optuna-Tuned LightGBM** | **Temporal CV (3 Folds)** | **\$2,531.36** | **+83.8%** |
| **Final Production Pipeline** | **Unseen 28-Week Holdout** | **\$2,334.58** | **+85.1%** |

### Unseen 28-Week Holdout Breakdown

- **Validation WMAE:** `$2,334.58`
- **Validation MAE:** `$2,313.09` | **RMSE:** `$4,141.88`
- **Holiday Week MAE:** `$2,484.58` vs **Normal Week MAE:** `$2,306.73` (demonstrating strong stability under 5x holiday weighting)

---

## 🏗️ System Architecture

```text
walmart-sales-forecasting/
├── data/
│   ├── raw/                             # Original Kaggle CSVs (train, features, stores, test)
│   └── processed/                       # Compressed Apache Parquet artifacts
│       ├── walmart_merged_clean.parquet # Standardized master dataset for EDA
│       ├── train_split.parquet          # Chronological historical training split
│       └── val_split.parquet            # Locked unseen future 28-week split
├── notebooks/
│   └── 01_eda_and_cleaning.ipynb        # Deep EDA, missingness audit & schema verification
├── src/
│   ├── config.py                        # Centralized paths, constants & identifiers (Zero hardcoding)
│   ├── utils.py                         # Dynamic regex snake_case converter & WMAE metric
│   ├── problem_spec.py                  # Formal Data Contract & primary-key validator
│   ├── ingest.py                        # Relational joins (many_to_one validated) -> Parquet
│   ├── data_prep.py                     # Deterministic cleaning + temporal split + leakage-free imputation
│   ├── features.py                      # Custom Scikit-Learn transformer + dynamic dtype selectors
│   ├── model_selection.py               # Expanding-window temporal CV benchmarking
│   ├── train.py                         # Optuna Bayesian hyperparameter tuning + .joblib export
│   └── evaluate.py                      # One-time unseen validation metrics & SHAP plots
├── app/
│   ├── api.py                           # Universal FastAPI REST service (CORS + Pydantic + Live SHAP)
│   ├── streamlit_app.py                 # SaaS-grade Streamlit UI client
│   └── dash_app.py                      # Plotly Dash + Dash Bootstrap Components (DBC) UI client
├── models/                              # Serialized .joblib pipeline, JSON metrics & evaluation PNGs
├── .streamlit/config.toml               # Custom dark theme configuration
├── requirements.txt
└── README.md
```

---

## 🔍 Key Engineering & Data Science Decisions

1. **Zero Data Leakage (Temporal Discipline):**
   - Partitioned panel data strictly by date (`train_split` < cutoff <= `val_split`) before computing any dataset-wide statistics.
   - Fitted all imputers, encoders, and scalers strictly inside each expanding-window CV fold.
2. **EDA-Driven, Horizon-Safe Feature Engineering:**
   - **Pre-Christmas Surge Discovery:** EDA revealed sales peak **1–2 weeks before December 25** rather than on Christmas week itself; engineered `days_to_christmas` and `is_pre_christmas` flags alongside cyclical `week_sin` / `week_cos` encodings.
   - **MNAR Promotional Tracking:** Identified a November 2011 structural rollout in `MarkDown1–5`; added binary activity flags (`mark_down_i_active`) prior to zero-imputation.
   - **Multi-Step Horizon Safety:** Excluded short-term lags (`lag_1`) that become unavailable (`NaN`) across a 28-week forecast horizon.
3. **Zero Hardcoding & Fast I/O:**
   - Dynamic regex `to_snake_case()` schema standardization, dynamic dtype column routing in `ColumnTransformer`, and compressed Apache Parquet storage.
4. **Decoupled Microservice Deployment:**
   - **FastAPI (`app/api.py`)** exposes `/health`, `/metadata`, and `/predict` endpoints returning both dollar forecasts and top-12 per-request **SHAP feature contributions**, consumed simultaneously by **Streamlit** and **Plotly Dash (DBC)**.

---

## 📈 Visual Insights & Model Explainability

| Unseen Validation Forecast & Residuals | Global Feature Impact (SHAP) |
| :---: | :---: |
| ![Actual vs Predicted](models/eval_actual_vs_predicted.png) | ![SHAP Summary](models/shap_summary.png) |

---

## 🚀 Quickstart & Local Execution

### 1. Environment Setup

```bash
git clone https://github.com
cd walmart-sales-forecasting

python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run End-to-End ML Pipeline

Place Kaggle's `train.csv`, `features.csv`, and `stores.csv` inside `data/raw/`, then execute:

```bash
python -m src.ingest           # Merge relational tables & validate schema -> Parquet
python -m src.data_prep        # Leakage-free cleaning & chronological split
python -m src.model_selection  # Benchmark 5 algorithms via temporal CV
python -m src.train            # Tune LightGBM with Optuna & export .joblib pipeline
python -m src.evaluate         # Evaluate once on unseen 28-week holdout & generate SHAP plots
```

### 3. Launch Decoupled Microservice & Dashboards

```bash
# Terminal 1: Start FastAPI ML Backend
uvicorn app.api:app --reload --port 8000

# Terminal 2: Start Streamlit Executive Dashboard
streamlit run app/streamlit_app.py

```

---

## 🛠️ Tech Stack

- **Data Processing & Storage:** Pandas, NumPy, Apache Parquet (`pyarrow`)
- **Machine Learning & Tuning:** Scikit-Learn (`Pipeline`, `ColumnTransformer`), LightGBM, XGBoost, Optuna
- **Explainability (XAI):** SHAP (`TreeExplainer`)
- **Backend & Frontends:** FastAPI, Uvicorn, Pydantic, Streamlit, Plotly Dash, Dash Bootstrap Components
