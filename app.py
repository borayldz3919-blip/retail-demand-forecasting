"""Retail Demand Forecasting – interactive demo (run: streamlit run app.py)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from model import PRODUCT_TYPES, SEASONS, load_data, predict_demand, train_and_evaluate  # noqa: E402

st.set_page_config(page_title="Retail Demand Forecasting", page_icon="🛒", layout="wide")


@st.cache_resource(show_spinner="Training models…")
def get_models():
    df = load_data()
    models, metrics = train_and_evaluate(df)
    return df, models, metrics


df, models, metrics = get_models()

st.title("🛒 Retail Demand Forecasting")
st.caption("by Bora Yıldız · supervised regression with scikit-learn")

with st.sidebar:
    st.header("Product & week")
    product = st.selectbox("Product type", PRODUCT_TYPES, index=PRODUCT_TYPES.index("Toys"))
    season = st.selectbox("Season", SEASONS)
    lo, hi = df.loc[df["Product_Type"] == product, "Price"].quantile([0.02, 0.98]).round(0)
    lo, hi = max(1.0, float(lo)), float(hi)
    price = st.slider("Price (USD)", min_value=lo, max_value=hi, value=float(round((lo + hi) / 3, 0)), step=0.5)
    promotion = st.toggle("On promotion")
    holiday = st.toggle("Holiday week")
    model_name = st.radio("Model", list(models.keys()))

model = models[model_name]
try:
    forecast = predict_demand(model, product, season, price, promotion, holiday)
except ValueError as e:
    st.error(str(e))
    st.stop()

base = predict_demand(model, product, season, price, 0, 0)
c1, c2, c3 = st.columns(3)
c1.metric("Forecast weekly demand", f"{forecast:,.0f} units")
c2.metric("Expected revenue", f"${forecast * price:,.0f}")
c3.metric("Effect of promotion / holiday", f"{forecast - base:+,.0f} units",
          help="Difference to the same week without promotion and holiday")

left, right = st.columns(2)
with left:
    st.subheader("Demand curve")
    prices = np.linspace(lo, hi, 40)
    curve = pd.DataFrame({"Price (USD)": prices,
                          "Demand": [predict_demand(model, product, season, p, promotion, holiday) for p in prices]})
    curve["Revenue / 10"] = curve["Price (USD)"] * curve["Demand"] / 10
    st.line_chart(curve, x="Price (USD)", y=["Demand", "Revenue / 10"])
    best = curve.loc[(curve["Price (USD)"] * curve["Demand"]).idxmax(), "Price (USD)"]
    st.caption(f"Revenue-maximising price in this range: about ${best:,.1f}")
with right:
    st.subheader("Same product across seasons")
    seasonal = pd.DataFrame({"Season": SEASONS,
                             "Demand": [predict_demand(model, product, s, price, promotion, holiday) for s in SEASONS]})
    st.bar_chart(seasonal, x="Season", y="Demand")

st.subheader("Model performance on the 30 % test set")
st.dataframe(metrics.style.format({"MAE": "{:.1f}", "RMSE": "{:.1f}", "R²": "{:.3f}"}))

with st.expander("Dataset sample"):
    st.dataframe(df.head(20))
