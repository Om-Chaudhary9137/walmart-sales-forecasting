# src/model_selection.py
import time
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline
import lightgbm as lgb
import xgboost as xgb

from src.config import (
    PROCESSED_FILES,
    MODELS_DIR,
    TARGET_COL,
    DATE_COL,
    HOLIDAY_COL,
    HOLIDAY_WEIGHT,
    NORMAL_WEIGHT,
    RANDOM_STATE,
)
from src.features import build_preprocessing_pipeline
from src.utils import calculate_wmae


def get_sample_weights(df: pd.DataFrame) -> np.ndarray:
    """
    Assign 5x sample weight to holiday weeks and 1x to normal weeks
    so models optimize directly for Walmart's WMAE business objective.
    """
    return np.where(df[HOLIDAY_COL] == 1, HOLIDAY_WEIGHT, NORMAL_WEIGHT)


def create_temporal_cv_folds(
    df: pd.DataFrame, n_splits: int = 3, fold_weeks: int = 16
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Create expanding-window chronological CV folds based on unique sorted dates.
    Prevents future data from leaking into earlier validation folds in panel data.
    """
    unique_dates = np.array(sorted(df[DATE_COL].unique()))
    total_weeks = len(unique_dates)
    folds: list[tuple[np.ndarray, np.ndarray]] = []

    # Build expanding window folds from the end of train_split backwards
    for split_idx in range(n_splits, 0, -1):
        val_end_idx = total_weeks - (split_idx - 1) * fold_weeks
        val_start_idx = val_end_idx - fold_weeks

        val_dates = set(unique_dates[val_start_idx:val_end_idx])
        train_cutoff = unique_dates[val_start_idx]

        train_mask = (df[DATE_COL] < train_cutoff).to_numpy()
        val_mask = df[DATE_COL].isin(val_dates).to_numpy()

        train_indices = np.where(train_mask)[0]
        val_indices = np.where(val_mask)[0]
        folds.append((train_indices, val_indices))

    return folds


def get_candidate_models() -> dict[str, tuple[object, bool]]:
    """
    Define baseline and candidate models along with whether they require numeric scaling.
    Format: {model_name: (estimator, scale_numeric)}
    """
    return {
        # Step 7: Simple Baselines
        "01_Baseline_Mean": (DummyRegressor(strategy="mean"), False),
        "02_Baseline_Ridge": (Ridge(alpha=10.0, random_state=RANDOM_STATE), True),
        # Step 8: Candidate Tree & Gradient Boosting Models
        "03_HistGradientBoosting": (
            HistGradientBoostingRegressor(
                max_iter=200,
                learning_rate=0.08,
                max_leaf_nodes=63,
                random_state=RANDOM_STATE,
            ),
            False,
        ),
        "04_XGBoost": (
            xgb.XGBRegressor(
                n_estimators=300,
                learning_rate=0.08,
                max_depth=8,
                subsample=0.8,
                colsample_bytree=0.8,
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
            False,
        ),
        "05_LightGBM": (
            lgb.LGBMRegressor(
                n_estimators=300,
                learning_rate=0.08,
                num_leaves=63,
                subsample_for_bin=50000,
                n_jobs=-1,
                random_state=RANDOM_STATE,
                verbose=-1,
            ),
            False,
        ),
    }


def run_model_selection() -> pd.DataFrame:
    """
    Evaluate all baseline and candidate models using expanding-window temporal CV
    strictly inside train_split.parquet.
    """
    print("Loading train_split.parquet for temporal cross-validation...")
    train_df = pd.read_parquet(PROCESSED_FILES["train_split"])

    X = train_df.drop(columns=[TARGET_COL])
    y = train_df[TARGET_COL].to_numpy()
    is_holiday_all = (train_df[HOLIDAY_COL] == 1).to_numpy()
    weights_all = get_sample_weights(train_df)

    # Generate 3 expanding-window temporal folds (each validation fold = 16 weeks)
    cv_folds = create_temporal_cv_folds(train_df, n_splits=3, fold_weeks=16)
    models = get_candidate_models()

    results: list[dict[str, object]] = []

    for model_name, (estimator, scale_flag) in models.items():
        start_time = time.time()
        fold_wmaes: list[float] = []

        for fold_num, (tr_idx, va_idx) in enumerate(cv_folds, 1):
            # Build a fresh leakage-free pipeline inside every fold
            pipeline = Pipeline(
                steps=[
                    ("prep", build_preprocessing_pipeline(scale_numeric=scale_flag)),
                    ("model", estimator),
                ]
            )

            X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]
            X_va, y_va = X.iloc[va_idx], y[va_idx]
            w_tr = weights_all[tr_idx]
            hol_va = is_holiday_all[va_idx]

            # Pass 5x holiday sample weights during model training
            pipeline.fit(X_tr, y_tr, model__sample_weight=w_tr)
            preds = np.asarray(pipeline.predict(X_va))

            score = calculate_wmae(y_true=y_va, y_pred=preds, is_holiday=hol_va)
            fold_wmaes.append(score)

        elapsed = round(time.time() - start_time, 2)
        mean_wmae = float(np.mean(fold_wmaes))
        std_wmae = float(np.std(fold_wmaes))

        print(
            f"{model_name:<25} | Mean CV WMAE: {mean_wmae:,.2f} (+/- {std_wmae:,.2f}) | Time: {elapsed}s"
        )

        results.append(
            {
                "model": model_name,
                "mean_cv_wmae": round(mean_wmae, 2),
                "std_cv_wmae": round(std_wmae, 2),
                "fit_time_sec": elapsed,
            }
        )

    results_df = pd.DataFrame(results).sort_values(by="mean_cv_wmae").reset_index(drop=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(MODELS_DIR / "cv_benchmark.csv", index=False)

    print("\n=== FINAL CV LEADERBOARD (Lower WMAE is Better) ===")
    print(results_df.to_string(index=False))
    return results_df


if __name__ == "__main__":
    run_model_selection()
