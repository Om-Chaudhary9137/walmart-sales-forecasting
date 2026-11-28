import pandas as pd
from src.config import (
    PROCESSED_FILES,
    PROCESSED_DATA_DIR,
    DATE_COL,
    HOLIDAY_COL,
    ENTITY_COLS,
    VAL_WEEKS,
)


def apply_deterministic_cleaning(df: pd.DataFrame) -> pd.DataFrame:
    """
    Perform row-level deterministic cleaning that introduces zero data leakage:
    1. Create binary flags indicating whether each markdown promotion was active.
    2. Fill structural NaNs in markdown columns with 0.0 (meaning no discount).
    3. Convert boolean is_holiday flag to integer (0/1) for model compatibility.
    """
    df_clean = df.copy()

    # Identify all promotional markdown columns dynamically
    markdown_cols = [col for col in df_clean.columns if col.startswith("mark_down")]

    # Add binary indicator flags before filling NaNs so the model knows tracking availability
    for col in markdown_cols:
        df_clean[f"{col}_active"] = df_clean[col].notnull().astype("int8")

    # Fill missing markdown values with 0.0 (no promotional discount running)
    df_clean[markdown_cols] = df_clean[markdown_cols].fillna(0.0)

    # Convert boolean holiday column to clean integer (1 = Holiday, 0 = Normal)
    df_clean[HOLIDAY_COL] = df_clean[HOLIDAY_COL].astype("int8")

    return df_clean


def chronological_train_val_split(
    df: pd.DataFrame, val_weeks: int = VAL_WEEKS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split panel time-series data chronologically using the last `val_weeks` as validation.
    Strictly prevents future information from leaking into the training set.
    """
    # Get sorted unique weekly dates across the dataset
    unique_dates = sorted(df[DATE_COL].unique())

    if len(unique_dates) <= val_weeks:
        raise ValueError(
            f"Not enough unique weeks ({len(unique_dates)}) to reserve {val_weeks} validation weeks."
        )

    # Determine the exact cutoff timestamp separating past (train) from future (validation)
    cutoff_date = unique_dates[-val_weeks]

    # Partition strictly by date
    train_df = df[df[DATE_COL] < cutoff_date].copy()
    val_df = df[df[DATE_COL] >= cutoff_date].copy()

    return train_df, val_df


def impute_macro_features_leakage_free(
    train_df: pd.DataFrame, val_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Fit median imputation strictly on train_df for macroeconomic columns and apply to both.
    (In train.csv, CPI/Unemployment have 0 nulls, but test/future data often has missing CPI).
    """
    train_out = train_df.copy()
    val_out = val_df.copy()

    macro_cols = ["temperature", "fuel_price", "cpi", "unemployment"]

    for col in macro_cols:
        if col in train_out.columns:
            # Compute median ONLY from the training split
            train_median = float(train_out[col].median())
            train_out[col] = train_out[col].fillna(train_median)
            val_out[col] = val_out[col].fillna(train_median)

    return train_out, val_out


def run_data_prep_pipeline() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load clean merged dataset, apply deterministic cleaning, split chronologically,
    impute macro features without leakage, and save train/val Parquet files.
    """
    print("Loading clean merged dataset...")
    df = pd.read_parquet(PROCESSED_FILES["merged_clean"])

    print("Applying deterministic row-level cleaning...")
    df_cleaned = apply_deterministic_cleaning(df)

    print(f"Splitting chronologically (reserving last {VAL_WEEKS} weeks for validation)...")
    train_df, val_df = chronological_train_val_split(df_cleaned, val_weeks=VAL_WEEKS)

    # Apply leakage-free statistical imputation
    train_df, val_df = impute_macro_features_leakage_free(train_df, val_df)

    # Sort both splits cleanly by entity and date
    sort_cols = ENTITY_COLS + [DATE_COL]
    train_df = train_df.sort_values(by=sort_cols).reset_index(drop=True)
    val_df = val_df.sort_values(by=sort_cols).reset_index(drop=True)

    # Save processed splits to Parquet
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_df.to_parquet(PROCESSED_FILES["train_split"], index=False)
    val_df.to_parquet(PROCESSED_FILES["val_split"], index=False)

    print(f"Train Split: {train_df.shape[0]:,} rows | {train_df[DATE_COL].min().date()} -> {train_df[DATE_COL].max().date()}")
    print(f"Val Split:   {val_df.shape[0]:,} rows | {val_df[DATE_COL].min().date()} -> {val_df[DATE_COL].max().date()}")
    print("Saved train_split.parquet and val_split.parquet successfully!")

    return train_df, val_df


if __name__ == "__main__":
    run_data_prep_pipeline()
