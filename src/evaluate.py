# src/evaluate.py
import json
import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from src.config import PROCESSED_FILES, MODELS_DIR, TARGET_COL, DATE_COL, HOLIDAY_COL
from src.utils import calculate_wmae


def run_final_evaluation() -> dict[str, float]:
    """
    Step 10 & Step 11:
    1. Load the saved production pipeline and evaluate ONCE on unseen val_split.parquet.
    2. Compute overall, holiday-only, and normal-week metrics.
    3. Generate Actual vs Predicted timeline plots and SHAP explainability charts.
    """
    sns.set_theme(style="whitegrid")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load tuned production pipeline and locked unseen validation split
    model_path = MODELS_DIR / "walmart_best_pipeline.joblib"
    pipeline = joblib.load(model_path)
    val_df = pd.read_parquet(PROCESSED_FILES["val_split"])

    X_val = val_df.drop(columns=[TARGET_COL])
    y_val = val_df[TARGET_COL].to_numpy()
    is_holiday_val = (val_df[HOLIDAY_COL] == 1).to_numpy()

    # 2. Generate predictions on unseen future weeks
    y_pred = np.asarray(pipeline.predict(X_val))

    # 3. Compute comprehensive business & statistical metrics
    overall_wmae = calculate_wmae(y_val, y_pred, is_holiday_val)
    overall_mae = float(mean_absolute_error(y_val, y_pred))
    overall_rmse = float(root_mean_squared_error(y_val, y_pred))

    holiday_mae = float(mean_absolute_error(y_val[is_holiday_val], y_pred[is_holiday_val]))
    normal_mae = float(mean_absolute_error(y_val[~is_holiday_val], y_pred[~is_holiday_val]))

    metrics = {
        "val_wmae": round(overall_wmae, 2),
        "val_mae": round(overall_mae, 2),
        "val_rmse": round(overall_rmse, 2),
        "holiday_week_mae": round(holiday_mae, 2),
        "normal_week_mae": round(normal_mae, 2),
    }

    print("\n=== STEP 10: FINAL UNSEEN VALIDATION EVALUATION (28 FUTURE WEEKS) ===")
    for k, v in metrics.items():
        print(f"{k:<20}: ${v:,.2f}")

    # Save metrics to JSON for README, FastAPI health/metrics endpoint, and Streamlit UI
    with open(MODELS_DIR / "eval_metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    # 4. Plot Weekly Aggregated Actual vs Predicted Sales on Validation Horizon
    eval_plot_df = pd.DataFrame(
        {
            "date": val_df[DATE_COL],
            "actual": y_val,
            "predicted": y_pred,
        }
    )
    weekly_agg = eval_plot_df.groupby("date")[["actual", "predicted"]].sum().reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # Left subplot: axes[0]
    axes[0].plot(
        weekly_agg["date"],
        weekly_agg["actual"] / 1e6,
        label="Actual Total Sales",
        marker="o",
        linewidth=2,
    )
    axes[0].plot(
        weekly_agg["date"],
        weekly_agg["predicted"] / 1e6,
        label="Predicted Total Sales",
        linestyle="--",
        marker="x",
        linewidth=2,
    )
    axes[0].set_title("Unseen Validation: Total Weekly Sales (Actual vs Predicted)")
    axes[0].set_ylabel("Total Sales ($ Millions)")
    axes[0].set_xlabel("Date")
    axes[0].legend()

    # Right subplot: axes[1]
    residuals = y_val - y_pred
    sns.histplot(residuals, bins=60, ax=axes[1], color="#2b5c8f")
    axes[1].axvline(0, color="red", linestyle="--", linewidth=1.5)
    axes[1].set_title("Prediction Residuals Distribution (Actual - Predicted)")
    axes[1].set_xlabel("Residual Error ($)")

    plt.tight_layout()
    plt.savefig(MODELS_DIR / "eval_actual_vs_predicted.png", dpi=150)
    plt.close()

    # 5. Step 11: SHAP Global Feature Importance & Beeswarm Explanations
    print("\n=== STEP 11: GENERATING SHAP EXPLANATIONS ===")
    preprocessor = pipeline.named_steps["prep"]
    tree_model = pipeline.named_steps["model"]

    # Transform validation features and extract clean feature names (index 1 after '__')
    X_val_transformed = preprocessor.transform(X_val)
    raw_names = preprocessor.named_steps["column_transform"].get_feature_names_out()
    clean_names = [name.split("__", 1)[1] for name in raw_names]

    # Sample 3,000 rows reproducibly for fast, exact TreeSHAP calculation
    rng = np.random.default_rng(seed=42)
    sample_idx = rng.choice(
        len(X_val_transformed), size=min(3000, len(X_val_transformed)), replace=False
    )
    X_sample_df = pd.DataFrame(X_val_transformed[sample_idx], columns=clean_names)

    explainer = shap.TreeExplainer(tree_model)
    shap_values = explainer.shap_values(X_sample_df)

    # Save SHAP Bar Summary Plot
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_sample_df, plot_type="bar", max_display=15, show=False)
    plt.title("Top 15 Most Influential Features (Mean |SHAP Value|)")
    plt.tight_layout()
    plt.savefig(MODELS_DIR / "shap_bar.png", dpi=150)
    plt.close()

    # Save SHAP Beeswarm Summary Plot
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_sample_df, max_display=15, show=False)
    plt.title("SHAP Impact Direction on Weekly Sales")
    plt.tight_layout()
    plt.savefig(MODELS_DIR / "shap_summary.png", dpi=150)
    plt.close()

    print("Saved evaluation metrics JSON, Actual vs Predicted plot, and SHAP charts in models/!")
    return metrics



if __name__ == "__main__":
    run_final_evaluation()
