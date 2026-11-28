# src/features.py
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from src.config import DATE_COL, HOLIDAY_COL


# Numeric columns (including entity IDs treated as numeric/categorical trees + engineered features)
def select_numeric_columns(df: pd.DataFrame) -> list[str]:
    """
    Dynamically return all numeric column names from a DataFrame.
    Avoids hardcoded lists and Scikit-Learn type-stub issues.
    """
    return df.select_dtypes(include=[np.number]).columns.tolist()


# Dynamically select all string/categorical columns at runtime (e.g., store_type)
def select_categorical_columns(df: pd.DataFrame) -> list[str]:
    """
    Dynamically return all non-numeric (categorical/string) column names.
    """
    return df.select_dtypes(exclude=[np.number]).columns.tolist()


class WalmartFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Custom Scikit-Learn transformer that generates domain-specific, horizon-safe
    calendar, holiday-proximity, promotional, and store-interaction features.
    """

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None):
        """
        Stateless deterministic transformer: no parameters need to be learned from data,
        so fit simply returns self without risking data leakage.
        """
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Create domain features from date, holidays, markdowns, and store attributes.
        """
        df = X.copy()
        dt = pd.to_datetime(df[DATE_COL])

        # 1. Calendar & Cyclical Seasonality Features
        df["year"] = dt.dt.year.astype("int16")
        df["month"] = dt.dt.month.astype("int8")
        df["week_of_year"] = dt.dt.isocalendar().week.astype("int8")
        df["day_of_year"] = dt.dt.dayofyear.astype("int16")

        # Cyclical encoding so week 52 and week 1 are mathematically close to each other
        df["week_sin"] = np.sin(2 * np.pi * df["week_of_year"] / 52.0)
        df["week_cos"] = np.cos(2 * np.pi * df["week_of_year"] / 52.0)

        # 2. Holiday Proximity Features (Captures Pre-Christmas & Thanksgiving surges found in EDA)
        # Christmas is fixed on Dec 25 every year
        christmas_dates = pd.to_datetime(df["year"].astype(str) + "-12-25")
        df["days_to_christmas"] = (christmas_dates - dt).dt.days

        # Flag the critical 2-week pre-Christmas gift shopping window (0 to 14 days before Dec 25)
        df["is_pre_christmas"] = (
            (df["days_to_christmas"] >= 0) & (df["days_to_christmas"] <= 14)
        ).astype("int8")

        # Flag peak November Thanksgiving/Black Friday window (week 47 of the year)
        df["is_thanksgiving_week"] = (df["week_of_year"] == 47).astype("int8")

        # 3. Promotional Markdown Aggregations
        markdown_cols = [f"mark_down_{i}" for i in range(1, 6) if f"mark_down_{i}" in df.columns]
        if markdown_cols:
            df["total_markdown"] = df[markdown_cols].sum(axis=1)
            df["active_markdown_count"] = (df[markdown_cols] > 0).sum(axis=1).astype("int8")
        else:
            df["total_markdown"] = 0.0
            df["active_markdown_count"] = 0

        # 4. Domain Interaction Features
        # Store size relative to store type helps distinguish large vs small Type A/B/C stores
        df["log_store_size"] = np.log1p(df["store_size"])
        df["holiday_x_size"] = df[HOLIDAY_COL] * df["log_store_size"]

        # Drop raw timestamp column after extracting all calendar signals
        df = df.drop(columns=[DATE_COL])

        return df


def build_preprocessing_pipeline(scale_numeric: bool = False) -> Pipeline:
    """
    Build an end-to-end Scikit-Learn preprocessing pipeline combining:
    1. Custom domain feature engineering (WalmartFeatureEngineer)
    2. ColumnTransformer for categorical encoding and optional numeric scaling
    """
    


    # Use StandardScaler for linear baseline models; pass through untouched for tree models
    num_transformer = StandardScaler() if scale_numeric else "passthrough"

    # One-hot encode store_type safely (handle_unknown='ignore' prevents inference crashes)
    cat_transformer = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", num_transformer, select_numeric_columns),
            ("cat", cat_transformer, select_categorical_columns),
        ],
        remainder="drop",
    )

    # Combine custom feature engineering and column transformations into one unified pipeline
    full_preprocessor = Pipeline(
        steps=[
            ("feature_engineering", WalmartFeatureEngineer()),
            ("column_transform", column_transformer),
        ]
    )

    return full_preprocessor
