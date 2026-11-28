<div align="center">

# 🛒 Walmart Enterprise Weekly Store Sales Forecasting & Explainability

[![Python](https://shields.io)](https://python.org)
[![LightGBM](https://shields.io)](https://readthedocs.io)
[![FastAPI](https://shields.io)](https://tiangolo.com)
[![Streamlit](https://shields.io)](https://streamlit.io)
[![SHAP](https://shields.io)](https://readthedocs.io)

**An end-to-end, leakage-free Machine Learning forecasting system predicting weekly department-level demand across 45 Walmart stores and 81 departments (421,570 panel records).**

</div>

---

## 🖥️ Live Interactive Dashboard & Decoupled Microservice UI

<p align="center">
  <b>Streamlit Executive Forecaster (Connected to FastAPI ML Engine + Live SHAP Explanations)</b><br/>
  <img src="models/streamlit_dashboard.png" alt="Streamlit Executive Dashboard" width="95%"/>
</p>

- **Real-Time Microservice Inference:** Streamlit (`:8501`) connect dynamically to the FastAPI backend (`:8000`) via REST endpoints (`/metadata`, `/predict`).
- **Per-Prediction Explainability:** Every forecast returns both the dollar sales prediction and the top feature-level dollar impacts computed live via `shap.TreeExplainer`.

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

## 🔍 Exploratory Data Analysis (EDA) & Modeling Decisions

<table>
  <tr>
    <td align="center" width="50%">
      <b>1. Target Skewness &amp; Customer Returns</b><br/>
      <img src="models/eda_01_target_distribution.png" alt="Target Distribution" width="100%"/>
    </td>
    <td align="center" width="50%">
      <b>2. Promotional Markdown Missingness (MNAR)</b><br/>
      <img src="models/eda_02_markdown_missingness.png" alt="Markdown Missingness" width="100%"/>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <b>3. Seasonality &amp; Store Type Hierarchy</b><br/>
      <img src="models/eda_03_seasonality_and_store_type.png" alt="Seasonality and Store Type" width="100%"/>
    </td>
    <td align="center" width="50%">
      <b>4. Numeric Feature Correlation Matrix</b><br/>
      <img src="models/eda_04_correlation_heatmap.png" alt="Correlation Heatmap" width="100%"/>
    </td>
  </tr>
</table>

### Key EDA Findings Translated into Features

1. **Pre-Christmas Surge Nuance:** Weekly sales peak **1–2 weeks before December 25** (gift shopping window) rather than on Christmas week itself, whereas Thanksgiving peaks on the exact holiday week. Engineered `days_to_christmas`, `is_pre_christmas`, `is_thanksgiving_week`, and cyclical `week_sin` / `week_cos` features.
2. **Structural Missingness (MNAR) in Markdowns:** `MarkDown1–5` were 100% unrecorded prior to November 2011. Created binary activity flags (`mark_down_i_active`) before filling `0.0` so tree models distinguish untracked weeks from zero-discount weeks.
3. **Negative Weekly Sales (Returns):** ~0.3% of rows contain negative sales due to net customer product returns; preserved valid return dynamics and avoided raw `log(y)` transformations.
4. **Zero Data Leakage & Horizon Safety:** Partitioned chronologically (`train_split` < cutoff <= `val_split`) before computing any statistics, and excluded short-term lags (`lag_1`) unavailable across a 28-week forecast horizon.

---

## 📈 Unseen Validation & SHAP Model Explainability

<p align="center">
  <b>Unseen 28-Week Forecast &amp; Residuals Distribution</b><br/>
  <img src="models/eval_actual_vs_predicted.png" alt="Actual vs Predicted" width="95%"/>
</p>

<table>
  <tr>
    <td align="center" width="50%">
      <b>Global Feature Importance (Mean |SHAP|)</b><br/>
      <img src="models/shap_bar.png" alt="SHAP Bar" width="100%"/>
    </td>
    <td align="center" width="50%">
      <b>Directional SHAP Beeswarm Impact</b><br/>
      <img src="models/shap_summary.png" alt="SHAP Summary" width="100%"/>
    </td>
  </tr>
</table>

### Key Explainability Insights

- **Baseline Demand Anchors:** `dept_id` (~\$12,800 mean impact) and `store_size` (~\$5,500 mean impact) establish baseline store-department capacity, with grocery departments (`90+`) driving up to `+$100,000` above global average.
- **Non-Linear Macro Effects:** Despite near-zero linear Pearson correlation in EDA, `cpi` and `unemployment` rank among top SHAP drivers because LightGBM captures non-linear regional purchasing-power shifts.
- **Unbiased Residuals:** Prediction errors cluster tightly around `$0` with symmetric tails across the unseen 28-week horizon.

---

## 🏗️ System Architecture & Repository Structure

```text
walmart-sales-forecasting/
├── data/
│   ├── raw/                                  # Original Kaggle CSVs (train, features, stores, test)
│   └── processed/                            # Compressed Apache Parquet artifacts
│       ├── walmart_merged_clean.parquet      # Standardized master dataset for EDA
│       ├── train_split.parquet               # Chronological historical training split
│       └── val_split.parquet                 # Locked unseen future 28-week split
├── notebooks/
│   └── 01_eda_and_cleaning.ipynb             # Deep EDA, missingness audit & schema verification
├── src/
│   ├── config.py                             # Centralized paths, constants & identifiers (Zero hardcoding)
│   ├── utils.py                              # Dynamic regex snake_case converter & WMAE metric
│   ├── problem_spec.py                       # Formal Data Contract & primary-key validator
│   ├── ingest.py                             # Relational joins (many_to_one validated) -> Parquet
│   ├── data_prep.py                          # Deterministic cleaning + temporal split + leakage-free imputation
│   ├── features.py                           # Custom Scikit-Learn transformer + dynamic dtype selectors
│   ├── model_selection.py                    # Expanding-window temporal CV benchmarking
│   ├── train.py                              # Optuna Bayesian hyperparameter tuning + .joblib export
│   └── evaluate.py                           # One-time unseen validation metrics & SHAP plots
├── app/
│   ├── api.py                                # Universal FastAPI REST service (CORS + Pydantic + Live SHAP)
│   ├── streamlit_app.py                      # SaaS-grade Streamlit UI client
│   └── dash_app.py                           # Plotly Dash + Dash Bootstrap Components (DBC) UI client
├── models/
│   ├── walmart_best_pipeline.joblib          # Serialized preprocessing + tuned LightGBM artifact
│   ├── cv_benchmark.csv                      # Cross-validation leaderboard
│   ├── eval_metrics.json                     # Unseen validation metrics
│   ├── streamlit_dashboard.png               # Streamlit executive dashboard screenshot
│   ├── eda_01_target_distribution.png        # Target skewness & signed-log distribution
│   ├── eda_02_markdown_missingness.png       # MNAR promotional markdown rollout analysis
│   ├── eda_03_seasonality_and_store_type.png # Holiday peaks & Store Type A/B/C hierarchy
│   ├── eda_04_correlation_heatmap.png        # Feature correlation matrix
│   ├── eval_actual_vs_predicted.png          # Unseen 28-week forecast & residual histogram
│   ├── shap_bar.png                          # Top 15 global feature impacts (Mean |SHAP|)
│   └── shap_summary.png                      # Directional SHAP Beeswarm plot
├── .streamlit/config.toml                    # Custom dark theme configuration
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 🔌 REST API & Multi-Frontend Microservice Architecture

The FastAPI backend (`app/api.py`) serves both **Streamlit** (`app/streamlit_app.py`) and **Plotly Dash DBC** (`app/dash_app.py`) simultaneously over HTTP:

