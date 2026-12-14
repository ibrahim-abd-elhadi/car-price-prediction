"""Used vehicle price estimator.  Run: streamlit run app/streamlit_app.py"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from car_price.data import FEATURES, REFERENCE_YEAR  # noqa: E402

st.set_page_config(page_title="Used Vehicle Price Estimator", page_icon="🚗")


@st.cache_resource
def load_model():
    return joblib.load(ROOT / "models" / "model.joblib")


bundle = load_model()
model = bundle["model"]

st.title("🚗 Used Vehicle Price Estimator")
st.caption(f"{bundle['name']} trained on 299 CarDekho listings. Prices in lakh ₹ (1 lakh = ₹100,000).")

c1, c2 = st.columns(2)
with c1:
    vehicle = st.radio("Vehicle type", ["Car", "Two-wheeler"], horizontal=True)
    present = st.number_input("Current ex-showroom price of a new one (lakh ₹)", 0.3, 100.0,
                              8.0 if vehicle == "Car" else 1.0, 0.1)
    year = st.slider("Model year", 2003, REFERENCE_YEAR, 2014)
    kms = st.number_input("Kilometres driven", 0, 500_000, 30_000, 1_000)
with c2:
    fuel = st.selectbox("Fuel", ["Petrol", "Diesel", "CNG"])
    transmission = st.selectbox("Transmission", ["Manual", "Automatic"])
    seller = st.selectbox("Seller", ["Dealer", "Individual"])
    owner = st.selectbox("Previous owners", [0, 1, 3])

X = pd.DataFrame([{
    "Age": REFERENCE_YEAR - year, "Present_Price": present, "Kms_Driven": kms, "Owner": owner,
    "Fuel_Type": fuel, "Seller_Type": seller, "Transmission": transmission, "Vehicle_Type": vehicle,
}])[FEATURES]

price = float(model.predict(X)[0])
st.divider()
m1, m2 = st.columns(2)
m1.metric("Estimated selling price", f"₹ {price:.2f} lakh", help=f"≈ ₹{price * 1e5:,.0f}")
if hasattr(model, "retained_value"):
    m2.metric("Value retained vs. new", f"{float(model.retained_value(X)[0]):.0%}")
st.caption("Typical error on unseen listings is about ±12%. Treat this as a starting point for negotiation, not an appraisal.")
