import re
import numpy as np
import pandas as pd
from src.config import HOLIDAY_WEIGHT, NORMAL_WEIGHT


def to_snake_case(col_name: str) -> str:
    """
    Convert any column name format (PascalCase, camelCase, spaces) into snake_case.
    Example: 'IsHoliday' -> 'is_holiday', 'MarkDown1' -> 'mark_down_1'
    """
    # Replace spaces and hyphens with underscores
    name = re.sub(r"[\s\-]+", "_", col_name.strip())
    # Add underscore before capital letters (e.g., IsHoliday -> Is_Holiday)
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    # Add underscore between letters and digits (e.g., MarkDown1 -> MarkDown_1)
    name = re.sub(r"([a-zA-Z])([0-9])", r"\1_\2", name)
    # Remove duplicate underscores and convert everything to lowercase
    return re.sub(r"_+", "_", name).lower()


def standardize_columns(
    df: pd.DataFrame, custom_renames: dict[str, str] | None = None
) -> pd.DataFrame:
    """
    Convert all DataFrame column names to snake_case and apply optional renames.
    """
    # Create a copy to avoid modifying the original DataFrame unexpectedly
    df_clean = df.copy()
    # Dynamically convert every column name to snake_case
    df_clean.columns = [to_snake_case(col) for col in df_clean.columns]
    # Rename specific columns if a mapping dictionary is provided
    if custom_renames is not None:
        df_clean = df_clean.rename(columns=custom_renames)
    return df_clean


def calculate_wmae(
    y_true: np.ndarray, y_pred: np.ndarray, is_holiday: np.ndarray
) -> float:
    """
    Compute Weighted Mean Absolute Error (WMAE) used in the Walmart competition.
    Holiday weeks receive a weight of 5, while normal weeks receive a weight of 1.
    """
    # Assign 5x weight to holiday rows and 1x weight to non-holiday rows
    weights = np.where(is_holiday, HOLIDAY_WEIGHT, NORMAL_WEIGHT)
    # Calculate the weighted average of absolute prediction errors
    wmae_score = np.sum(weights * np.abs(y_true - y_pred)) / np.sum(weights)
    return float(wmae_score)
