# app/streamlit_app.py
import sys
import json
from pathlib import Path

# Ensure project root is in sys.path when launched via `streamlit run app/streamlit_app.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import requests
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from src.config import MODELS_DIR

# 1. Page Configuration
st.set_page_config(
    page_title="Walmart AI Demand Forecaster",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 2. Custom CSS for Executive Metric Cards & Gradient Prediction Banner
st.markdown(
    """
    <style>
    div[data-testid="stMetric"] {
        background-color: #161B22;
        border: 1px solid #30363D;
        padding: 16px 20px;
        border-radius: 12px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.25);
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.9rem;
        color: #8B949E;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.75rem;
        font-weight: 700;
        color: #58A6FF;
    }
    .prediction-card {
        background: linear-gradient(135deg, #0D2818 0%, #161B22 100%);
        border: 1px solid #2EA043;
        border-radius: 14px;
        padding: 24px;
        margin-bottom: 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# 3. Top Header Banner
st.markdown("## 🛒 Walmart Enterprise Weekly Sales Forecaster")
st.caption("Decoupled Microservice Architecture • **FastAPI ML Engine** + **Live SHAP Explainability**")

# 4. Sidebar Controls
with st.sidebar:
    st.markdown("### 🔌 Backend Connection")
    api_base_url = st.text_input(
        "FastAPI Endpoint URL", value="http://127.0.0.1:8000", label_visibility="collapsed"
    ).rstrip("/")

    try:
        meta_resp = requests.get(f"{api_base_url}/metadata", timeout=15)
        meta_resp.raise_for_status()
        meta_payload = meta_resp.json()
        metrics = meta_payload["metrics"]
        store_lookup = meta_payload["stores"]
        st.success("● API Online (FastAPI v3.0)")
    except Exception as e:
        st.error(f"● API Offline: {e}")
        st.stop()

    st.divider()
    st.markdown("### 🏬 Store & Calendar")
    sorted_store_ids = sorted(int(k) for k in store_lookup.keys())
    store_id = st.selectbox("Store ID", options=sorted_store_ids, index=0)
    store_info = store_lookup[str(store_id)]

    dept_id = st.number_input("Department ID (1–99)", min_value=1, max_value=99, value=92)
    forecast_date = st.date_input("Target Week Date", value=pd.to_datetime("2012-12-14"))
    is_holiday = st.toggle("Major Holiday Week (5x WMAE Weight)", value=False)

    with st.expander("🏷️ Promotional Markdowns ($)", expanded=False):
        md1 = st.number_input("MarkDown 1 ($)", min_value=0.0, value=0.0, step=500.0)
        md2 = st.number_input("MarkDown 2 ($)", min_value=0.0, value=0.0, step=500.0)
        md3 = st.number_input("MarkDown 3 ($)", min_value=0.0, value=0.0, step=500.0)
        md4 = st.number_input("MarkDown 4 ($)", min_value=0.0, value=0.0, step=500.0)
        md5 = st.number_input("MarkDown 5 ($)", min_value=0.0, value=0.0, step=500.0)

    with st.expander("🌦️ Weather & Macro Indicators", expanded=False):
        temp = st.slider("Temperature (°F)", 0.0, 110.0, 60.0)
        fuel = st.slider("Fuel Price ($/gal)", 2.0, 5.0, 3.5)
        cpi = st.slider("Consumer Price Index (CPI)", 120.0, 230.0, 175.0)
        unemp = st.slider("Unemployment Rate (%)", 3.0, 15.0, 7.5)

# 5. Top Executive KPI Row
k1, k2, k3, k4 = st.columns(4)
k1.metric("Validation WMAE", f"${metrics['val_wmae']:,.2f}", delta="-85.1% vs Baseline", delta_color="inverse")
k2.metric("Validation MAE", f"${metrics['val_mae']:,.2f}")
k3.metric("Holiday Week MAE", f"${metrics['holiday_week_mae']:,.2f}")
k4.metric("Normal Week MAE", f"${metrics['normal_week_mae']:,.2f}")

st.markdown("<br>", unsafe_allow_html=True)

# 6. Build JSON Payload & Call FastAPI /predict
payload = {
    "store_id": int(store_id),
    "dept_id": int(dept_id),
    "date": str(forecast_date),
    "is_holiday": int(is_holiday),
    "store_type": str(store_info["store_type"]),
    "store_size": float(store_info["store_size"]),
    "temperature": float(temp),
    "fuel_price": float(fuel),
    "cpi": float(cpi),
    "unemployment": float(unemp),
    "mark_down_1": float(md1),
    "mark_down_2": float(md2),
    "mark_down_3": float(md3),
    "mark_down_4": float(md4),
    "mark_down_5": float(md5),
}

response = requests.post(f"{api_base_url}/predict", json=payload, timeout=15)

# 7. Multi-Tab Layout
tab_forecast, tab_validation, tab_global_shap = st.tabs(
    ["🔮 Live Forecast & SHAP", "📈 Validation Track Record", "🧠 Global Model Drivers"]
)

with tab_forecast:
    if response.status_code == 200:
        result = response.json()
        pred_val = result["predicted_weekly_sales"]
        base_val = result["base_value"]
        diff_from_avg = pred_val - base_val

        col_left, col_right = st.columns([1, 1.5], gap="large")

        with col_left:
            st.markdown(
                f"""
                <div class="prediction-card">
                    <div style="color:#8B949E; font-size:0.95rem; font-weight:600;">PREDICTED WEEKLY SALES</div>
                    <div style="color:#3FB950; font-size:2.6rem; font-weight:800; margin:6px 0;">${pred_val:,.2f}</div>
                    <div style="color:#C9D1D9; font-size:0.9rem;">
                        {'▲' if diff_from_avg >= 0 else '▼'} <b>${abs(diff_from_avg):,.2f}</b> vs Global Baseline (${base_val:,.2f})
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("#### 📋 Request Context")
            context_df = pd.DataFrame(
                {
                    "Attribute": ["Store ID & Format", "Floor Area", "Department ID", "Target Date", "Holiday Weight"],
                    "Value": [
                        f"Store #{store_id} (Type {store_info['store_type']})",
                        f"{store_info['store_size']:,.0f} sq. ft.",
                        f"Dept #{dept_id}",
                        str(forecast_date),
                        "5x (Holiday)" if is_holiday else "1x (Regular)",
                    ],
                }
            )
            st.dataframe(context_df, hide_index=True, use_container_width=True)

            st.download_button(
                label="⬇️ Download Forecast Payload (JSON)",
                data=json.dumps({"request": payload, "response": result}, indent=2),
                file_name=f"walmart_forecast_s{store_id}_d{dept_id}_{forecast_date}.json",
                mime="application/json",
                use_container_width=True,
            )

        with col_right:
            st.markdown("#### 🔍 Why Did the Model Predict This? (Live SHAP Dollar Impact)")
            shap_dict = result["shap_contributions"]
            features = list(shap_dict.keys())[::-1]
            values = list(shap_dict.values())[::-1]
            colors = ["#3FB950" if v >= 0 else "#F85149" for v in values]

            
            fig = go.Figure(
                go.Bar(
                    x=values,
                    y=features,
                    orientation="h",
                    marker=dict(color=colors, line=dict(width=0)),
                    text=[f"${v:+,.0f}" for v in values],
                    textposition="outside",
                    hovertemplate="<b>%{y}</b><br>Impact: $%{x:+,.2f}<extra></extra>",
                )
            )
            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="#161B22",
                plot_bgcolor="#161B22",
                xaxis_title="SHAP Dollar Contribution ($)",
                yaxis_title="",
                height=440,
                margin=dict(l=10, r=60, t=20, b=40),
                xaxis=dict(zeroline=True, zerolinewidth=1.5, zerolinecolor="#8B949E", gridcolor="#30363D"),
            )
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.error(f"API Error ({response.status_code}): {response.text}")

with tab_validation:
    st.markdown("#### 📈 Unseen 28-Week Future Validation Performance")
    eval_img = MODELS_DIR / "eval_actual_vs_predicted.png"
    if eval_img.exists():
        st.image(str(eval_img), use_container_width=True)

with tab_global_shap:
    st.markdown("#### 🧠 Global Feature Importance & Directional Beeswarm")
    c1, c2 = st.columns(2)
    if (MODELS_DIR / "shap_bar.png").exists():
        c1.image(str(MODELS_DIR / "shap_bar.png"), caption="Mean |SHAP| Dollar Impact", use_container_width=True)
    if (MODELS_DIR / "shap_summary.png").exists():
        c2.image(str(MODELS_DIR / "shap_summary.png"), caption="Directional Beeswarm Impact", use_container_width=True)
