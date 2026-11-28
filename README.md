# 🛒 Walmart Store Sales Forecasting & Explainability

![Python](https://shields.io)
![LightGBM](https://shields.io)
![FastAPI](https://shields.io)
![Streamlit](https://shields.io)
![SHAP](https://shields.io)

An end-to-end Machine Learning project that predicts weekly department-level sales across **45 Walmart stores and 81 departments** (421,570 records). The system uses a leakage-free pipeline, Optuna hyperparameter tuning, SHAP explainability, a FastAPI backend, and interactive Streamlit & Plotly Dash dashboards.

---

## 🖥️ Live Dashboard Preview

![Streamlit Dashboard](models/dashboard.png)

- **FastAPI Backend (`:8000`):** Serves real-time predictions and per-request SHAP feature impacts via REST API.
- **Interactive Dashboards:** Both **Streamlit (`:8501`)** and **Plotly Dash (`:8050`)** connect to the FastAPI endpoint to display live sales forecasts and feature explanations.

---

## 🎯 Business Goal & Metric

Accurate weekly sales forecasts help retail teams prevent **stockouts** (lost revenue) and **overstocking** (storage and spoilage costs). Because holiday weeks carry much higher business risk, models are evaluated using **Weighted Mean Absolute Error (WMAE)**, which gives **5x weight** to major holiday weeks (Super Bowl, Labor Day, Thanksgiving, Christmas).

---

## 📊 Model Performance & Results

We used a **chronological split** (holding out the final **28 future weeks** as an unseen validation set) and **3-fold expanding-window time-series cross-validation** on the training data:

| Model / Stage | Validation Method | WMAE (\$) | Improvement vs Baseline |
| :--- | :--- | :---: | :---: |
| Mean Baseline | Temporal CV | \$15,640.90 | — |
| Ridge Regression | Temporal CV | \$14,945.53 | +4.4% |
| HistGradientBoosting | Temporal CV | \$3,444.65 | +78.0% |
| Default LightGBM | Temporal CV | \$3,154.62 | +79.8% |
| Default XGBoost | Temporal CV | \$2,804.92 | +82.1% |
| **Optuna-Tuned LightGBM** | **Temporal CV** | **\$2,531.36** | **+83.8%** |
| **Final Production Pipeline** | **Unseen 28-Week Holdout** | **\$2,334.58** | **+85.1%** |

### Unseen Holdout Summary
- **Validation WMAE:** `$2,334.58`
- **Validation MAE:** `$2,313.09` | **RMSE:** `$4,141.88`
- **Holiday Week MAE:** `$2,484.58` vs **Normal Week MAE:** `$2,306.73`

---

## 🔍 Exploratory Data Analysis (EDA)

| Target Distribution & Returns | Promotional Markdown Missingness |
| :---: | :---: |
| ![Target Distribution](models/eda_01_target_distribution.png) | ![Markdown Missingness](models/eda_02_markdown_missingness.png) |
| **Seasonality & Store Type Impact** | **Feature Correlation Matrix** |
| ![Seasonality and Store Type](models/eda_03_seasonality_and_store_type.png) | ![Correlation Heatmap](models/eda_04_correlation_heatmap.png) |

### Key Takeaways from EDA
1. **Pre-Christmas Surge:** Sales peak **1–2 weeks before Christmas** due to gift shopping, while Thanksgiving peaks during the exact holiday week. We added `days_to_christmas`, `is_pre_christmas`, and cyclical `week_sin` / `week_cos` features.
2. **Markdown Tracking Rollout:** `MarkDown1–5` were unrecorded before November 2011. We created binary activity flags (`mark_down_i_active`) before filling missing values with `0.0`.
3. **Negative Sales (Returns):** ~0.3% of rows reflect net customer returns and were preserved as valid business data.
4. **No Data Leakage:** All splits were done chronologically by date, and short-term lags (`lag_1`) unavailable across a 28-week horizon were avoided.

---

## 📈 Validation & SHAP Explainability

![Actual vs Predicted](models/eval_actual_vs_predicted.png)

| Top Features (Mean \|SHAP\|) | Directional Feature Impact (Beeswarm) |
| :---: | :---: |
| ![SHAP Bar](models/shap_bar.png) | ![SHAP Summary](models/shap_summary.png) |

### Key Explainability Insights
- **Primary Drivers:** `dept_id` and `store_size` establish baseline sales capacity, with high-volume grocery departments (`90+`) pushing forecasts up to `+$100,000` above average.
- **Macro Signals:** Although `cpi` and `unemployment` showed near-zero linear correlation, tree splits capture their non-linear regional impact.
- **Balanced Errors:** Residuals center tightly around `$0` with no major systematic bias.

---

## 🏗️ Project Structure

```text
walmart-sales-forecasting/
├── data/
│   ├── raw/                  # Original Kaggle CSV files
│   └── processed/            # Clean & chronological train/val Parquet splits
├── notebooks/
│   └── 01_eda_and_cleaning.ipynb
├── src/
│   ├── config.py             # Centralized paths, column names & constants
│   ├── utils.py              # Dynamic snake_case formatter & WMAE metric
│   ├── problem_spec.py       # Schema validation contract
│   ├── ingest.py             # Merges raw CSVs into clean Parquet
│   ├── data_prep.py          # Cleaning & chronological train/val split
│   ├── features.py           # Scikit-Learn feature engineering pipeline
│   ├── model_selection.py    # Temporal CV comparison across 5 models
│   ├── train.py              # Optuna tuning & .joblib pipeline export
│   └── evaluate.py           # Unseen validation metrics & SHAP charts
├── app/
│   ├── api.py                # FastAPI REST backend (/health, /metadata, /predict)
│   ├── streamlit_app.py      # Streamlit dashboard client
│   └── dash_app.py           # Plotly Dash Bootstrap dashboard client
├── models/                   # Saved .joblib model, JSON metrics & PNG charts
├── .streamlit/config.toml    # Dark theme settings
├── requirements.txt
└── README.md
```

---

## 🚀 How to Run Locally

### 1. Setup Environment

```bash
git clone https://github.com/Om-Chaudhary9137/walmart-sales-forecasting.git
cd walmart-sales-forecasting

python -m venv .venv
source .venv/bin/activate      # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the ML Pipeline

Place `train.csv`, `features.csv`, and `stores.csv` in `data/raw/`, then run:

```bash
python -m src.ingest
python -m src.data_prep
python -m src.model_selection
python -m src.train
python -m src.evaluate
```

### 3. Start API & Dashboards

```bash
# Terminal 1: FastAPI Backend (http://127.0.0)
uvicorn app.api:app --reload --port 8000

# Terminal 2: Streamlit Dashboard (http://127.0.0.1:8501)
streamlit run app/streamlit_app.py

```

---

## 🛠️ Tech Stack

- **Data & Storage:** Python, Pandas, NumPy, Apache Parquet (`pyarrow`)
- **ML & Tuning:** Scikit-Learn, LightGBM, XGBoost, Optuna
- **Explainability:** SHAP
- **Deployment:** FastAPI, Uvicorn, Pydantic, Streamlit
