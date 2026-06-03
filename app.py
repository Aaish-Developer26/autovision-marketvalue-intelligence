import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best_advanced_model.joblib"
METADATA_PATH = ROOT / "models" / "app_metadata.json"

REFERENCE_YEAR = 2019  # matches clean_truecar.py (max Year in dataset + 1)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metadata():
    with open(METADATA_PATH) as f:
        return json.load(f)


def build_input_row(make, model_name, year, mileage, city, state):
    vehicle_age = max(REFERENCE_YEAR - year, 1)
    mileage_per_year = mileage / vehicle_age
    log_mileage = float(np.log1p(mileage))
    make_model = make + "_" + model_name

    return pd.DataFrame([{
        "Year": year,
        "Mileage": mileage,
        "VehicleAge": vehicle_age,
        "MileagePerYear": mileage_per_year,
        "LogMileage": log_mileage,
        "City": city,
        "State": state,
        "Make": make,
        "Model": model_name,
        "MakeModel": make_model,
    }])


def price_label(predicted, asking):
    ratio = asking / predicted
    if ratio < 0.90:
        return "Underpriced", "green", f"Listed ${predicted - asking:,.0f} below market value — potential deal."
    elif ratio > 1.10:
        return "Overpriced", "red", f"Listed ${asking - predicted:,.0f} above market value."
    else:
        return "Fairly Priced", "orange", "Listed close to predicted market value."


# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AutoVision — Used Car Market Value",
    page_icon="🚗",
    layout="centered",
)

st.title("🚗 AutoVision Market Value Intelligence")
st.markdown(
    "Predict the **fair market price** of a used car — trained on **1.2 million US listings** "
    "using a Random Forest model (R² = 0.893, MAE = $2,238)."
)
st.markdown("---")

model = load_model()
metadata = load_metadata()

# ── Input form ───────────────────────────────────────────────────────────────
st.subheader("Car Details")

col1, col2 = st.columns(2)

with col1:
    make = st.selectbox("Make", metadata["makes"], index=metadata["makes"].index("Toyota") if "Toyota" in metadata["makes"] else 0)
    year = st.slider("Year", min_value=1997, max_value=2018, value=2015)
    city = st.text_input("City", value="Chicago")

with col2:
    model_name = st.text_input("Model (e.g. Camry, Civic, F-150)", value="Camry")
    mileage = st.number_input("Mileage", min_value=0, max_value=500000, value=40000, step=1000)
    state = st.selectbox("State", metadata["states"], index=metadata["states"].index("IL") if "IL" in metadata["states"] else 0)

st.markdown("---")
st.subheader("Optional: Price Check")
asking_price = st.number_input(
    "Enter a listing price to see if it's a good deal (leave 0 to skip)",
    min_value=0, value=0, step=500
)

predict_clicked = st.button("🔍 Predict Market Value", type="primary", use_container_width=True)

# ── Prediction ────────────────────────────────────────────────────────────────
if predict_clicked:
    if not model_name.strip():
        st.warning("Please enter a car model name.")
    else:
        input_df = build_input_row(make, model_name.strip(), year, int(mileage), city.strip(), state)
        predicted = float(model.predict(input_df)[0])
        predicted = max(predicted, 500)

        st.markdown("---")
        st.subheader("Prediction Result")

        res_col1, res_col2, res_col3 = st.columns(3)
        res_col1.metric("Predicted Market Value", f"${predicted:,.0f}")
        res_col2.metric("Lower Bound (~15%)", f"${predicted * 0.85:,.0f}")
        res_col3.metric("Upper Bound (~15%)", f"${predicted * 1.15:,.0f}")

        if asking_price > 0:
            label, color, explanation = price_label(predicted, asking_price)
            st.markdown(f"### Pricing Verdict: :{color}[{label}]")
            st.info(explanation)

        with st.expander("See input features sent to model"):
            st.dataframe(input_df, use_container_width=True)

        st.caption(
            "Model: Random Forest Tuned · Trained on 500K TrueCar listings · "
            "R² = 0.893 · MAE = $2,238"
        )
