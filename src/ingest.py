import pandas as pd
from src.config import (
    RAW_FILES,
    PROCESSED_FILES,
    PROCESSED_DATA_DIR,
    SEMANTIC_RENAMES,
    DATE_COL,
    HOLIDAY_COL,
    ENTITY_COLS,
)
from src.utils import standardize_columns
from src.problem_spec import ProblemContract


def load_raw_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load raw train, features, and stores CSV files and standardize their column names.
    """
    # Load raw CSV files from the paths defined in config.py
    train_raw = pd.read_csv(RAW_FILES["train"])
    features_raw = pd.read_csv(RAW_FILES["features"])
    stores_raw = pd.read_csv(RAW_FILES["stores"])

    # Dynamically convert all column names to snake_case and apply semantic renames
    train_df = standardize_columns(train_raw, custom_renames=SEMANTIC_RENAMES)
    features_df = standardize_columns(features_raw, custom_renames=SEMANTIC_RENAMES)
    stores_df = standardize_columns(stores_raw, custom_renames=SEMANTIC_RENAMES)

    return train_df, features_df, stores_df


def merge_relational_tables(
    train_df: pd.DataFrame,
    features_df: pd.DataFrame,
    stores_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Merge train sales with store metadata and weekly external features cleanly.
    """
    # Step 1: Merge train sales with store metadata (store_type, store_size) on store_id
    merged_df = pd.merge(
        left=train_df,
        right=stores_df,
        on="store_id",
        how="left",
        validate="many_to_one",  # Ensures each store_id in stores_df is unique
    )

    # Step 2: Drop duplicate is_holiday column from features_df before merging
    # Both train.csv and features.csv contain IsHoliday; keeping one prevents _x/_y suffixes
    features_clean = features_df.drop(columns=[HOLIDAY_COL], errors="ignore")

    # Step 3: Merge with external weekly features (temperature, fuel, cpi, markdowns)
    merged_df = pd.merge(
        left=merged_df,
        right=features_clean,
        on=["store_id", DATE_COL],
        how="left",
        validate="many_to_one",  # Ensures each (store_id, date) in features is unique
    )

    # Step 4: Parse date column into proper datetime64 format
    merged_df[DATE_COL] = pd.to_datetime(merged_df[DATE_COL])

    # Step 5: Sort chronologically by store, department, and date for panel consistency
    sort_cols = ENTITY_COLS + [DATE_COL]
    merged_df = merged_df.sort_values(by=sort_cols).reset_index(drop=True)

    return merged_df


def run_ingestion_pipeline() -> pd.DataFrame:
    """
    Execute full ingestion, schema validation, and save master Parquet artifact.
    """
    print("Loading raw CSV files and standardizing schema...")
    train_df, features_df, stores_df = load_raw_tables()

    print("Merging relational tables...")
    merged_df = merge_relational_tables(train_df, features_df, stores_df)

    # Validate the merged dataset against our Step 1 ProblemContract
    contract = ProblemContract()
    contract.validate_merged_schema(merged_df, is_train=True)

    # Check for duplicate primary keys (store_id, dept_id, date)
    pk_cols = ENTITY_COLS + [DATE_COL]
    duplicate_count = merged_df.duplicated(subset=pk_cols).sum()
    if duplicate_count > 0:
        raise ValueError(f"Found {duplicate_count} duplicate rows on primary keys!")

    # Ensure processed directory exists and save as compressed Parquet
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    output_path = PROCESSED_FILES["merged_clean"]
    merged_df.to_parquet(output_path, index=False)

    print(f"Success! Saved clean merged dataset to: {output_path}")
    print(f"Dataset Shape: {merged_df.shape[0]:,} rows x {merged_df.shape[1]} columns")
    return merged_df


if __name__ == "__main__":
    run_ingestion_pipeline()
