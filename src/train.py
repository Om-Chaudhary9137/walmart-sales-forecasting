import joblib
import optuna
import numpy as np
import pandas as pd
from typing import Any
import lightgbm as lgb
from sklearn.pipeline import Pipeline

from src.config import PROCESSED_FILES, MODELS_DIR, TARGET_COL, HOLIDAY_COL, RANDOM_STATE
from src.features import build_preprocessing_pipeline
from src.model_selection import get_sample_weights, create_temporal_cv_folds
from src.utils import calculate_wmae

# Keep terminal output clean during Optuna search
optuna.logging.set_verbosity(optuna.logging.WARNING)


def tune_lightgbm_with_optuna(
    X: pd.DataFrame,
    y: np.ndarray,
    is_holiday: np.ndarray,
    weights: np.ndarray,
    cv_folds: list[tuple[np.ndarray, np.ndarray]],
    n_trials: int = 15,
) -> dict[str, Any]:
    """
    Use Optuna Bayesian optimization to find optimal LightGBM hyperparameters
    evaluated strictly across expanding-window temporal CV folds.
    """
    print(f"Starting Optuna hyperparameter search ({n_trials} trials)...")

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 250, 700),
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.15, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 31, 127),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 100),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "n_jobs": -1,
            "random_state": RANDOM_STATE,
            "verbose": -1,
        }

        fold_scores: list[float] = []
        for tr_idx, va_idx in cv_folds:
            pipeline = Pipeline(
                steps=[
                    ("prep", build_preprocessing_pipeline(scale_numeric=False)),
                    ("model", lgb.LGBMRegressor(**params)),
                ]
            )
            pipeline.fit(X.iloc[tr_idx], y[tr_idx], model__sample_weight=weights[tr_idx])
            preds = np.asarray(pipeline.predict(X.iloc[va_idx]))
            fold_scores.append(calculate_wmae(y[va_idx], preds, is_holiday[va_idx]))

        return float(np.mean(fold_scores))

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials)

    print(f"Best Optuna CV WMAE: {study.best_value:,.2f}")
    print(f"Best Hyperparameters: {study.best_params}")
    return study.best_params


def run_final_training() -> None:
    """
    Tune LightGBM on temporal CV, retrain on 100% of train_split, and export .joblib pipeline.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_parquet(PROCESSED_FILES["train_split"])

    X = train_df.drop(columns=[TARGET_COL])
    y = train_df[TARGET_COL].to_numpy()
    is_holiday = (train_df[HOLIDAY_COL] == 1).to_numpy()
    weights = get_sample_weights(train_df)

    # Reuse the exact same temporal CV folds from model_selection.py
    cv_folds = create_temporal_cv_folds(train_df, n_splits=3, fold_weeks=16)

    # 1. Tune hyperparameters
    best_params = tune_lightgbm_with_optuna(X, y, is_holiday, weights, cv_folds, n_trials=15)

    # 2. Fit final tuned pipeline on the entire training split
    print("Training final tuned pipeline on full train_split...")
    final_estimator = lgb.LGBMRegressor(
        **best_params, n_jobs=-1, random_state=RANDOM_STATE, verbose=-1
    )
    final_pipeline = Pipeline(
        steps=[
            ("prep", build_preprocessing_pipeline(scale_numeric=False)),
            ("model", final_estimator),
        ]
    )
    final_pipeline.fit(X, y, model__sample_weight=weights)

    # 3. Export self-contained pipeline artifact
    model_path = MODELS_DIR / "walmart_best_pipeline.joblib"
    joblib.dump(final_pipeline, model_path)
    print(f"Saved tuned production pipeline to: {model_path}")


if __name__ == "__main__":
    run_final_training()
