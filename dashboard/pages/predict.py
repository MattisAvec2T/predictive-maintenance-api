import os
import streamlit as st
import requests

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.title("Simuler un scénario machine")

with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    with col1:
        vibration_rms = st.number_input("Vibration RMS", value=0.45, step=0.01, min_value=0.0)
        temperature_motor = st.number_input("Température moteur (°C)", value=72.0, step=0.5)
        current_phase_avg = st.number_input("Courant de phase moyen (A)", value=12.0, step=0.1, min_value=0.0)
        rpm = st.number_input("RPM", value=1500.0, step=10.0, min_value=0.0)
        machine_type = st.selectbox("Type de machine", ["pump", "compressor", "motor", "turbine"])
    with col2:
        pressure_level = st.number_input("Niveau de pression (bar)", value=3.2, step=0.1, min_value=0.0)
        hours_since_maintenance = st.number_input("Heures depuis la dernière maintenance", value=200.0, step=1.0, min_value=0.0)
        ambient_temp = st.number_input("Température ambiante (°C)", value=22.5, step=0.5)
        operating_mode = st.selectbox("Mode opératoire", ["normal", "degraded", "maintenance"])

    submitted = st.form_submit_button("Prédire")

if submitted:
    payload = {
        "vibration_rms": vibration_rms,
        "temperature_motor": temperature_motor,
        "current_phase_avg": current_phase_avg,
        "pressure_level": pressure_level,
        "rpm": rpm,
        "hours_since_maintenance": hours_since_maintenance,
        "ambient_temp": ambient_temp,
        "operating_mode": operating_mode,
        "machine_type": machine_type,
    }
    try:
        resp = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
        resp.raise_for_status()
        result = resp.json()

        risk_colors = {"Faible": st.success, "Modéré": st.warning, "Élevé": st.error}
        display = risk_colors.get(result["risk_level"], st.info)
        display(
            f"Risque de panne dans les 24h : **{result['risk_level']}** — "
            f"probabilité **{result['probability']:.1%}** "
            f"(seuil de décision : {result['threshold_used']:.0%}, modèle : {result['model_used']})"
        )

        st.subheader("Pourquoi cette prédiction ?")
        st.caption("Facteurs ayant le plus influencé cette prédiction précise (SHAP, explicabilité locale).")
        for factor in result["top_factors"]:
            arrow = "🔺" if factor["contribution"] > 0 else "🔻"
            st.write(f"{arrow} **{factor['feature']}** — {factor['direction']} (contribution : {factor['contribution']:+.3f})")

    except requests.exceptions.HTTPError as e:
        st.error(f"Erreur API : {e.response.status_code} — {e.response.text}")
    except requests.exceptions.ConnectionError:
        st.error("Impossible de joindre l'API")
