import math
from datetime import datetime, timezone
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split

st.set_page_config(page_title="CO2 + MOF-303 ML Dashboard", page_icon="🛰️", layout="wide")

FEATURES = [
    "initial_co2_ppm",
    "temperature_c",
    "humidity_pct",
    "mof_mass_g",
    "mof_thickness_mm",
    "airflow_lpm",
    "contact_time_s",
]
TARGET = "final_co2_ppm"
CHAMBER_VOLUME_L = 7.5


@st.cache_data
def make_demo_data(n=2500, seed=42):
    rng = np.random.default_rng(seed)
    initial = rng.uniform(400, 10000, n)
    temp = rng.uniform(15, 40, n)
    humidity = rng.uniform(20, 85, n)
    mass = rng.uniform(0.25, 2.0, n)
    thickness = rng.uniform(1.0, 20.0, n)
    airflow = rng.uniform(0.2, 5.0, n)
    contact = rng.uniform(2, 90, n)
    kinetic = 1 - np.exp(-0.55 * ((mass * contact) / (airflow * 8 + 0.25)))
    humidity_factor = np.clip(1.05 - 0.0045 * (humidity - 35), 0.65, 1.10)
    temperature_factor = np.clip(1 - 0.0018 * (temp - 25)**2, 0.70, 1.0)
    concentration_factor = 1 / (1 + initial / 18000)
    fraction = np.clip(0.42 * kinetic * humidity_factor * temperature_factor * concentration_factor, 0, 0.65)
    final = np.clip(initial * (1 - fraction) + rng.normal(0, np.maximum(2, initial * 0.003), n), 0, initial)
    return pd.DataFrame(dict(
        initial_co2_ppm=initial,
        temperature_c=temp,
        humidity_pct=humidity,
        mof_mass_g=mass,
        mof_thickness_mm=thickness,
        airflow_lpm=airflow,
        contact_time_s=contact,
        final_co2_ppm=final,
    ))


def train(df):
    required = FEATURES + [TARGET]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError("Missing CSV columns: " + ", ".join(missing))
    cols = required + (["experiment_id"] if "experiment_id" in df.columns else [])
    clean = df[cols].copy()
    for c in required:
        clean[c] = pd.to_numeric(clean[c], errors="coerce")
    clean = clean.dropna(subset=required)
    clean = clean[(clean.initial_co2_ppm > 0) & (clean.final_co2_ppm >= 0)
        & (clean.final_co2_ppm <= clean.initial_co2_ppm * 1.05)
        & clean.temperature_c.between(-10, 60) & clean.humidity_pct.between(0, 100)
        & (clean.mof_mass_g > 0) & (clean.mof_thickness_mm > 0)
        & (clean.airflow_lpm > 0) & (clean.contact_time_s > 0)]
    if len(clean) < 30:
        raise ValueError(f"Only {len(clean)} valid rows. At least 30 are required by this demo; collect more independent runs.")
    X, y = clean[FEATURES], clean[TARGET]
    if "experiment_id" in clean and clean.experiment_id.nunique() >= 5:
        split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        a, b = next(split.split(X, y, groups=clean.experiment_id))
        Xtr, Xte, ytr, yte = X.iloc[a], X.iloc[b], y.iloc[a], y.iloc[b]
    else:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    test_model = RandomForestRegressor(n_estimators=300, max_depth=12, min_samples_leaf=2, random_state=42, n_jobs=-1)
    test_model.fit(Xtr, ytr)
    pred = test_model.predict(Xte)
    metrics = {"MAE (ppm)": mean_absolute_error(yte, pred),
        "RMSE (ppm)": math.sqrt(mean_squared_error(yte, pred)),
        "R²": r2_score(yte, pred), "Valid rows": len(clean)}
    final_model = RandomForestRegressor(n_estimators=300, max_depth=12, min_samples_leaf=2, random_state=42, n_jobs=-1)
    final_model.fit(X, y)
    return final_model, metrics, clean


if "model" not in st.session_state:
    st.session_state.model, st.session_state.metrics, _ = train(make_demo_data())
    st.session_state.source = "synthetic theoretical demonstration data"

st.title("🛰️ CO₂ Monitoring and MOF-303 Adsorption Prediction")
st.caption("Random Forest Regression | Research prototype | 7.5 L chamber reference")
st.warning("The starter model uses synthetic illustrative data, not measured MOF-303 results. Its predictions and metrics demonstrate the software workflow only. Upload real experimental measurements before making scientific performance claims.")

predict_tab, train_tab, csv_tab, info_tab = st.tabs(["CO₂ Prediction", "Train with Experimental Data", "CSV Format", "Model Information"])

with predict_tab:
    st.subheader("Chamber operating conditions")
    a, b, c = st.columns(3)
    initial = a.number_input("Inlet CO₂ (ppm)", min_value=1.0, value=1000.0)
    temp = a.number_input("Temperature (°C)", min_value=-10.0, max_value=60.0, value=25.0)
    humidity = b.number_input("Relative humidity (%)", min_value=0.0, max_value=100.0, value=50.0)
    mass = b.number_input("MOF-303 mass (g)", min_value=0.01, value=1.0)
    thickness = b.number_input("MOF-303 thickness (mm)", min_value=0.1, value=5.0)
    airflow = c.number_input("Airflow (L/min)", min_value=0.01, value=1.0)
    contact = c.number_input("Contact time (seconds)", min_value=0.1, value=30.0)
    st.subheader("Monitoring metadata (optional)")
    x, y, z = st.columns(3)
    lat = x.text_input("GPS latitude")
    lon = y.text_input("GPS longitude")
    area = z.number_input("Monitored area (m²)", min_value=0.0, value=0.0)
    if st.button("Predict outlet CO₂", type="primary"):
        row = pd.DataFrame([dict(initial_co2_ppm=initial, temperature_c=temp, humidity_pct=humidity,
            mof_mass_g=mass, mof_thickness_mm=thickness, airflow_lpm=airflow, contact_time_s=contact)])
        out = float(st.session_state.model.predict(row[FEATURES])[0])
        out = min(max(out, 0), initial)
        reduction = initial - out
        efficiency = 100 * reduction / initial

        # Estimate the gas-phase CO2 removed from the chamber concentration change.
        # Assumes a well-mixed 7.5 L chamber, ideal-gas behavior and 1 atm pressure.
        pressure_pa = 101325.0
        chamber_volume_m3 = CHAMBER_VOLUME_L / 1000.0
        temperature_k = temp + 273.15
        delta_co2_mole_fraction = reduction * 1e-6
        co2_adsorbed_mg = (
            delta_co2_mole_fraction * pressure_pa * chamber_volume_m3
            / (8.314462618 * temperature_k) * 44.01 * 1000
        )
        adsorption_capacity_mg_g = co2_adsorbed_mg / mass

        st.subheader("Prediction results")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Predicted outlet CO₂", f"{out:.1f} ppm")
        m2.metric("Predicted reduction", f"{reduction:.1f} ppm")
        m3.metric("Predicted removal fraction", f"{efficiency:.2f}%")
        m4.metric("Estimated CO₂ adsorbed", f"{co2_adsorbed_mg:.4f} mg")
        st.metric("Estimated adsorption capacity", f"{adsorption_capacity_mg_g:.4f} mg/g")
        fig, ax = plt.subplots()
        ax.bar(["Inlet / initial", "Predicted outlet"], [initial, out])
        ax.set_ylabel("CO₂ concentration (ppm)")
        ax.set_title("Inlet vs predicted outlet CO₂")
        ax.grid(axis="y", alpha=0.25)
        st.pyplot(fig)
        plt.close(fig)
        st.write("**Model source:**", st.session_state.source)
        st.write(f"**Nominal residence-time estimate:** {CHAMBER_VOLUME_L / airflow * 60:.1f} seconds")
        st.write("**Timestamp:**", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"))
        st.write(f"**GPS:** {lat or 'Not supplied'}, {lon or 'Not supplied'}")
        st.write(f"**Monitored area:** {area:.2f} m²")

        # Complete input/output record for display and download.
        result_details = pd.DataFrame([{
            "Timestamp (UTC)": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "Inlet CO2 (ppm)": initial,
            "Temperature (°C)": temp,
            "Relative humidity (%)": humidity,
            "MOF-303 mass (g)": mass,
            "MOF-303 thickness (mm)": thickness,
            "Airflow (L/min)": airflow,
            "Contact time (seconds)": contact,
            "GPS latitude": lat or "Not supplied",
            "GPS longitude": lon or "Not supplied",
            "Monitored area (m²)": area,
            "Chamber volume (L)": CHAMBER_VOLUME_L,
            "Pressure assumed (atm)": 1.0,
            "Predicted outlet CO2 (ppm)": round(out, 4),
            "Predicted CO2 reduction (ppm)": round(reduction, 4),
            "Predicted CO2 removal (%)": round(efficiency, 4),
            "Estimated CO2 adsorbed (mg)": round(co2_adsorbed_mg, 6),
            "Estimated adsorption capacity (mg/g)": round(adsorption_capacity_mg_g, 6),
            "Nominal residence-time estimate (seconds)": round(CHAMBER_VOLUME_L / airflow * 60, 2),
            "Model source": st.session_state.source,
        }])
        st.subheader("Complete input and output summary")
        st.dataframe(result_details, use_container_width=True)
        st.download_button(
            "Download complete results (CSV)",
            data=result_details.to_csv(index=False).encode("utf-8"),
            file_name="co2_mof303_prediction_results.csv",
            mime="text/csv",
        )
        st.caption("CO₂ adsorbed is an ideal-gas estimate derived from the predicted concentration decrease in the 7.5 L chamber. It assumes 1 atm pressure and a well-mixed chamber; it is not a direct measurement of CO₂ mass on the MOF.")
        st.info("This is a model prediction, not a sensor measurement. Residence-time estimate assumes the full 7.5 L chamber; actual gas contact time may differ.")

with train_tab:
    st.subheader("Train using measured chamber data")
    uploaded = st.file_uploader("Upload experimental CSV", type=["csv"])
    if uploaded is not None and st.button("Train model using this CSV", type="primary"):
        try:
            new_model, metrics, cleaned = train(pd.read_csv(uploaded))
            st.session_state.model, st.session_state.metrics = new_model, metrics
            st.session_state.source = "user-uploaded experimental CSV"
            st.success("Model trained using uploaded data.")
            st.json(metrics)
            st.dataframe(cleaned.head(10), use_container_width=True)
        except Exception as e:
            st.error(f"Training error: {e}")
    st.caption("The trained model is kept in the active app session. After a fresh restart, upload the dataset and train again.")

with csv_tab:
    st.markdown("Required columns: `initial_co2_ppm, temperature_c, humidity_pct, mof_mass_g, mof_thickness_mm, airflow_lpm, contact_time_s, final_co2_ppm`")
    st.markdown("Optional: `experiment_id` — recommended to keep independent experimental runs separate during evaluation.")
    sample = pd.DataFrame([dict(initial_co2_ppm=1000, temperature_c=25, humidity_pct=50, mof_mass_g=1.0,
        mof_thickness_mm=5.0, airflow_lpm=1.0, contact_time_s=30, final_co2_ppm=920, experiment_id="run_001")])
    st.dataframe(sample, use_container_width=True)
    st.download_button("Download CSV template", sample.to_csv(index=False).encode(), "experimental_data_template.csv", "text/csv")
    st.caption("Example row is for file formatting only; it is not experimental evidence.")

with info_tab:
    st.markdown("**Algorithm:** Random Forest Regression (300 trees)")
    st.markdown("**Input features:** " + ", ".join(FEATURES))
    st.markdown("**Target:** `final_co2_ppm`")
    st.markdown("**Evaluation:** MAE, RMSE and R² on held-out test data.")
    st.write("Current model source:", st.session_state.source)
    st.write("Current evaluation metrics:", st.session_state.metrics)
    st.info("Do not report synthetic-data metrics as experimental accuracy. Evaluate on independent measured experimental runs.")

st.divider()
st.caption("Research prototype. Outdoor drone monitoring and controlled adsorption-chamber measurements are different: a chamber prediction does not prove CO₂ reduction across the monitored outdoor area.")
