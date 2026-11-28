# app/api.py
import json
import joblib
import shap
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from src.config import MODELS_DIR, PROCESSED_FILES

# Initialize FastAPI application
app = FastAPI(
    title="Walmart Store Sales Forecasting API",
    description="Universal ML REST API serving Streamlit, Dash DBC, and external clients.",
    version="3.0.0",
)

# Enable CORS so browser-based frontends (Dash DBC on :8050, Streamlit on :8501) can call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load serialized pipeline and validation metrics once at startup
pipeline = joblib.load(MODELS_DIR / "walmart_best_pipeline.joblib")
with open(MODELS_DIR / "eval_metrics.json", "r") as f:
    eval_metrics: dict[str, float] = json.load(f)

# Build clean, JSON-serializable store lookup with explicit native Python types
val_df = pd.read_parquet(PROCESSED_FILES["val_split"])
unique_stores_df = val_df[["store_id", "store_type", "store_size"]].drop_duplicates()

store_lookup: dict[int, dict[str, str | float]] = {
    int(s_id): {
        "store_type": str(s_type),
        "store_size": float(s_size),
    }
    for s_id, s_type, s_size in zip(
        unique_stores_df["store_id"].tolist(),
        unique_stores_df["store_type"].tolist(),
        unique_stores_df["store_size"].tolist(),
    )
}

# Pre-initialize SHAP TreeExplainer once at startup for fast inference explanations
preprocessor = pipeline.named_steps["prep"]
tree_model = pipeline.named_steps["model"]
shap_explainer = shap.TreeExplainer(tree_model)


class SalesForecastRequest(BaseModel):
    """Input schema validated strictly by Pydantic."""
    store_id: int = Field(..., ge=1, le=45)
    dept_id: int = Field(..., ge=1, le=99)
    date: str = Field(..., description="Forecast week date in YYYY-MM-DD format")
    is_holiday: int = Field(0, ge=0, le=1)
    store_type: str = Field(..., pattern="^[ABC]$")
    store_size: float = Field(..., gt=0)
    temperature: float = Field(65.0)
    fuel_price: float = Field(3.50, gt=0)
    cpi: float = Field(175.0, gt=0)
    unemployment: float = Field(7.5, gt=0)
    mark_down_1: float = Field(0.0, ge=0)
    mark_down_2: float = Field(0.0, ge=0)
    mark_down_3: float = Field(0.0, ge=0)
    mark_down_4: float = Field(0.0, ge=0)
    mark_down_5: float = Field(0.0, ge=0)


class SalesForecastResponse(BaseModel):
    """Output schema returned to Streamlit, Dash DBC, or any API client."""
    predicted_weekly_sales: float
    base_value: float
    model_val_wmae: float
    shap_contributions: dict[str, float]


@app.get("/health")
def health_check() -> dict[str, object]:
    """Check API health and expose validation benchmark metrics."""
    return {"status": "healthy", "validation_metrics": eval_metrics}


@app.get("/metadata")
def get_store_metadata() -> dict[str, object]:
    """Provide store_id -> (store_type, store_size) mapping and metrics to UI clients."""
    return {"stores": store_lookup, "metrics": eval_metrics}


@app.post("/predict", response_model=SalesForecastResponse)
def predict_weekly_sales(request: SalesForecastRequest) -> SalesForecastResponse:
    """Predict weekly sales and return top 12 SHAP dollar feature impacts."""
    try:
        input_dict = request.model_dump()
        for i in range(1, 6):
            input_dict[f"mark_down_{i}_active"] = int(input_dict[f"mark_down_{i}"] > 0)

        input_df = pd.DataFrame([input_dict])

        # 1. Predict weekly sales as a clean native Python float
        prediction = float(np.squeeze(pipeline.predict(input_df)).item())

        # Helper function to unpack tuple cleanly without indexing errors
        def get_abs_impact(pair: tuple[str, float]) -> float:
            _, impact_val = pair
            return abs(impact_val)

        # 2. Compute live SHAP values for this single prediction row
        X_trans = preprocessor.transform(input_df)
        raw_names = preprocessor.named_steps["column_transform"].get_feature_names_out()
        clean_names: list[str] = [str(n).split("__", 1).pop() for n in raw_names]

        # Extract 1D SHAP values as native Python floats and scalar base value via .item()
        shap_vals_list: list[float] = [
            float(v)
            for v in np.asarray(shap_explainer.shap_values(X_trans)).reshape(-1).tolist()
        ]
        base_val = float(np.squeeze(shap_explainer.expected_value).item())

        # Build typed (feature_name, dollar_impact) pairs and sort by magnitude
        feature_impacts: list[tuple[str, float]] = [
            (name, round(val, 2))
            for name, val in zip(clean_names, shap_vals_list)
        ]
        feature_impacts.sort(key=get_abs_impact, reverse=True)

        contributions: dict[str, float] = dict(feature_impacts[:12])

        return SalesForecastResponse(
            predicted_weekly_sales=round(prediction, 2),
            base_value=round(base_val, 2),
            model_val_wmae=eval_metrics["val_wmae"],
            shap_contributions=contributions,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(exc)}")
