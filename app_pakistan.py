import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "pakwheels_model.joblib"
METADATA_PATH = ROOT / "models" / "pakwheels_metadata.json"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metadata():
    with open(METADATA_PATH) as f:
        return json.load(f)


def to_lakhs(pkr: float) -> str:
    return f"{pkr / 100_000:.1f} Lakh"


def build_row(make, model_name, vehicle_age, mileage, fuel_type, transmission, engine_cc, city):
    mileage = max(mileage, 1)
    vehicle_age = max(vehicle_age, 1)
    return pd.DataFrame([{
        "VehicleAge":     vehicle_age,
        "Mileage":        mileage,
        "MileagePerYear": mileage / vehicle_age,
        "LogMileage":     float(np.log1p(mileage)),
        "EngineCapacity": engine_cc,
        "Make":           make,
        "ModelName":      model_name,
        "FuelType":       fuel_type,
        "Transmission":   transmission,
        "City":           city,
    }])


def forecast(model, make, model_name, base_age, base_mileage,
             fuel_type, transmission, engine_cc, city, avg_km_per_year, years=10):
    rows = []
    prev_price = None
    for offset in range(years + 1):
        age = base_age + offset
        km = base_mileage + offset * avg_km_per_year
        row = build_row(make, model_name, age, km, fuel_type, transmission, engine_cc, city)
        price = float(model.predict(row)[0])
        # Cars only depreciate — cap at previous year's value to remove model artifacts
        if prev_price is not None:
            price = min(price, prev_price)
        price = max(price, 10_000)
        prev_price = price
        rows.append({"Year Offset": offset, "VehicleAge": age, "Mileage (km)": km, "Price (PKR)": price})
    return pd.DataFrame(rows)


def sell_recommendation(df: pd.DataFrame) -> str:
    prices = df["Price (PKR)"].tolist()
    drops = [(prices[i] - prices[i + 1]) / prices[i] * 100 for i in range(len(prices) - 1)]
    steepest = drops.index(max(drops))        # year with biggest single-year drop
    total_lost = (prices[0] - prices[-1]) / prices[0] * 100
    already_lost = (prices[0] - prices[1]) / prices[0] * 100 if len(prices) > 1 else 0

    if steepest == 0:
        return (f"**Sell soon.** The steepest value drop ({drops[0]:.1f}%) happens in the very next year. "
                "Selling now maximises your return.")
    elif steepest <= 2:
        return (f"**Sell within {steepest + 1} year(s).** "
                f"The biggest single-year drop ({drops[steepest]:.1f}%) hits in year {steepest + 1}. "
                "Get out before that drop.")
    else:
        if already_lost < 5:
            return (f"**Hold for now.** Depreciation is gradual early on. "
                    f"The steepest drop ({drops[steepest]:.1f}%) comes around year {steepest + 1}. "
                    "You have time.")
        else:
            return (f"**Consider selling.** The car has already lost {already_lost:.1f}% of its value in the "
                    f"last year. Total projected 10-year loss: {total_lost:.0f}%.")


# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Pakistan Car Value Forecaster",
    page_icon="🇵🇰",
    layout="wide",
)

st.title("🇵🇰 Pakistan Car Value Forecaster")
st.markdown(
    "Predict how much your car will be worth over the next **10 years** — "
    "powered by a LightGBM model trained on **47,000+ PakWheels listings** (R² = 0.93)."
)
st.markdown("---")

model = load_model()
meta = load_metadata()

ref_year = meta["reference_year"]           # 2024
avg_km = meta["avg_annual_km"]              # ~9,285

# ── Sidebar inputs ────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Car Details")

    make = st.selectbox("Make", meta["makes"],
                        index=meta["makes"].index("Toyota") if "Toyota" in meta["makes"] else 0)
    available_models = meta.get("models_by_make", {}).get(make, [])
    model_name = st.selectbox("Model", available_models) if available_models else st.text_input("Model", value="")
    mfg_year = st.slider("Year of Manufacture", min_value=1990, max_value=2024, value=2018)
    current_mileage = st.number_input("Current Mileage (km)", min_value=0, max_value=900_000,
                                      value=50_000, step=5_000)
    fuel_type = st.selectbox("Fuel Type", meta["fuel_types"],
                             index=meta["fuel_types"].index("Petrol") if "Petrol" in meta["fuel_types"] else 0)
    transmission = st.selectbox("Transmission", meta["transmissions"],
                                index=meta["transmissions"].index("Automatic") if "Automatic" in meta["transmissions"] else 0)
    engine_cc = st.number_input("Engine Capacity (cc)", min_value=100, max_value=9999, value=1300, step=100)
    city = st.selectbox("City", meta["cities"],
                        index=meta["cities"].index("Karachi") if "Karachi" in meta["cities"] else 0)

    st.markdown("---")
    st.subheader("Projection Settings")
    annual_km = st.slider("Expected km driven per year", min_value=5_000, max_value=30_000,
                          value=avg_km, step=1_000)

    forecast_years = st.slider("Forecast horizon (years)", min_value=3, max_value=10, value=7)

    st.markdown("---")
    asking_price_lakh = st.number_input(
        "Your asking price (Lakhs PKR, optional)",
        min_value=0.0, value=0.0, step=0.5,
        help="Enter what someone is asking for this car — we'll tell you if it's a good deal."
    )

    predict_clicked = st.button("🔍 Forecast Value", type="primary", use_container_width=True)

# ── Main panel ────────────────────────────────────────────────────────────────
if predict_clicked:
    base_age = max(ref_year - mfg_year, 1)
    df_forecast = forecast(model, make, str(model_name).strip(), base_age, int(current_mileage),
                           fuel_type, transmission, int(engine_cc), city,
                           int(annual_km), years=forecast_years)

    current_price = df_forecast.loc[0, "Price (PKR)"]
    final_price = df_forecast.iloc[-1]["Price (PKR)"]
    total_loss_pct = (current_price - final_price) / current_price * 100

    # ── Top metrics ───────────────────────────────────────────────────────────
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Current Estimated Value", to_lakhs(current_price),
              help="Predicted fair market value today based on PakWheels data")
    m2.metric(f"Value in {forecast_years} Years", to_lakhs(final_price),
              delta=f"-{to_lakhs(current_price - final_price)}", delta_color="inverse")
    m3.metric("Total Depreciation", f"{total_loss_pct:.1f}%")
    yearly_avg = total_loss_pct / forecast_years
    m4.metric("Avg Loss Per Year", f"{yearly_avg:.1f}%")

    st.markdown("---")

    # ── Depreciation curve ────────────────────────────────────────────────────
    st.subheader("📉 Depreciation Curve")

    chart_df = df_forecast.copy()
    chart_df["Value (Lakhs)"] = chart_df["Price (PKR)"] / 100_000
    chart_df["% Value Retained"] = chart_df["Price (PKR)"] / current_price * 100
    chart_df.index = [f"Now" if i == 0 else f"+{i}yr" for i in range(len(chart_df))]

    col_chart, col_table = st.columns([3, 2])

    with col_chart:
        st.line_chart(chart_df[["Value (Lakhs)"]], height=320)

    with col_table:
        display_df = chart_df[["VehicleAge", "Mileage (km)", "Value (Lakhs)", "% Value Retained"]].copy()
        display_df["Value (Lakhs)"] = display_df["Value (Lakhs)"].map("{:.1f}".format)
        display_df["% Value Retained"] = display_df["% Value Retained"].map("{:.1f}%".format)
        display_df["Mileage (km)"] = display_df["Mileage (km)"].map("{:,.0f}".format)
        display_df.index.name = "Year"
        st.dataframe(display_df, use_container_width=True)

    st.markdown("---")

    # ── Recommendation ────────────────────────────────────────────────────────
    st.subheader("💡 Sell / Hold Recommendation")
    rec = sell_recommendation(df_forecast)
    st.info(rec)

    # ── Optional deal check ───────────────────────────────────────────────────
    if asking_price_lakh > 0:
        asking_pkr = asking_price_lakh * 100_000
        ratio = asking_pkr / current_price
        st.markdown("---")
        st.subheader("🏷️ Is It a Good Deal?")

        diff_lakh = abs(asking_pkr - current_price) / 100_000
        if ratio < 0.90:
            st.success(f"**Underpriced by {diff_lakh:.1f} Lakhs.** "
                       f"Asking price is {(1-ratio)*100:.1f}% below predicted market value. Looks like a deal.")
        elif ratio > 1.10:
            st.error(f"**Overpriced by {diff_lakh:.1f} Lakhs.** "
                     f"Asking price is {(ratio-1)*100:.1f}% above predicted market value. Negotiate down.")
        else:
            st.warning(f"**Fairly priced** — within 10% of predicted market value ({to_lakhs(current_price)}).")

    st.markdown("---")
    st.caption(
        f"Model: LightGBM · Trained on 47,608 PakWheels listings · R² = 0.93 · "
        f"Reference year: {ref_year} · Avg annual km assumed: {annual_km:,}"
    )

else:
    st.info("👈 Fill in your car details on the left and click **Forecast Value** to see the depreciation curve.")

    st.markdown("### How it works")
    st.markdown("""
    1. **Enter your car details** — make, model, year, mileage, engine, city
    2. **We predict the current market value** using a machine learning model trained on 47,000+ real PakWheels listings
    3. **We simulate future years** — each year adds age and your expected annual km driven
    4. **You get a depreciation curve** showing the car's predicted value year by year
    5. **We recommend when to sell** based on where the steepest value drop occurs
    6. **Optional:** Enter an asking price to instantly check if it's a good deal, overpriced, or underpriced
    """)

    col1, col2, col3 = st.columns(3)
    col1.metric("Training Data", "47,608 listings")
    col2.metric("Model Accuracy (R²)", "0.93")
    col3.metric("Source", "PakWheels.com")
