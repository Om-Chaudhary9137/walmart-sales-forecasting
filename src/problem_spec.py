from dataclasses import dataclass
import pandas as pd
from src.config import TARGET_COL, DATE_COL, HOLIDAY_COL, ENTITY_COLS


@dataclass(frozen=True)
class ProblemContract:
    """
    Formal specification and validation contract for the Walmart Forecasting problem.
    Prevents silent schema drift or invalid assumptions in downstream scripts.
    """
    target: str = TARGET_COL
    date_col: str = DATE_COL
    holiday_col: str = HOLIDAY_COL
    entity_keys: tuple[str, ...] = tuple(ENTITY_COLS)
    min_stores: int = 45
    max_dept_id: int = 99

    def validate_merged_schema(self, df: pd.DataFrame, is_train: bool = True) -> None:
        """
        Verify that required columns exist and primary keys have no missing values.
        """
        # Build the list of mandatory columns based on train vs inference mode
        required_cols = list(self.entity_keys) + [self.date_col, self.holiday_col]
        if is_train:
            required_cols.append(self.target)

        # Check if any mandatory column is missing
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Schema Contract Violated! Missing columns: {missing_cols}")

        # Ensure primary entity keys and date contain zero null values
        key_cols = list(self.entity_keys) + [self.date_col]
        if df[key_cols].isnull().any().any():
            raise ValueError("Data Integrity Error! Null values found in primary keys (store_id, dept_id, date).")
