from pathlib import Path

# Automatically detect the root folder of the project
ROOT_DIR: Path = Path(__file__).resolve().parent.parent

# Define main directories for raw data, processed data, and trained models
RAW_DATA_DIR: Path = ROOT_DIR / "data" / "raw"
PROCESSED_DATA_DIR: Path = ROOT_DIR / "data" / "processed"
MODELS_DIR: Path = ROOT_DIR / "models"

# Define paths for all raw Kaggle CSV input files
RAW_FILES: dict[str, Path] = {
    "train": RAW_DATA_DIR / "train.csv",
    "features": RAW_DATA_DIR / "features.csv",
    "stores": RAW_DATA_DIR / "stores.csv",
    "test": RAW_DATA_DIR / "test.csv",
}

# Define paths for clean and leakage-free Parquet output files
PROCESSED_FILES: dict[str, Path] = {
    "merged_clean": PROCESSED_DATA_DIR / "walmart_merged_clean.parquet",
    "train_split": PROCESSED_DATA_DIR / "train_split.parquet",
    "val_split": PROCESSED_DATA_DIR / "val_split.parquet",
}

# Define semantic renames that regex cannot automatically guess
SEMANTIC_RENAMES: dict[str, str] = {
    "store": "store_id",
    "dept": "dept_id",
    "type": "store_type",
    "size": "store_size",
}

# Centralize core column names so scripts never hardcode strings
TARGET_COL: str = "weekly_sales"
DATE_COL: str = "date"
HOLIDAY_COL: str = "is_holiday"
ENTITY_COLS: list[str] = ["store_id", "dept_id"]

# Define business metric weights (Holiday errors cost 5x more than normal weeks)
HOLIDAY_WEIGHT: float = 5.0
NORMAL_WEIGHT: float = 1.0

# Reserve the last 28 weeks strictly for chronological validation (no future leakage)
VAL_WEEKS: int = 28

# Global random seed to ensure reproducible experiments
RANDOM_STATE: int = 42
