import os
import streamlit as st
import requests

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.title("Maintenance Prédictive Industrielle")
st.markdown("Vue d'ensemble du service de prédiction de panne (`failure_within_24h`).")

try:
    health = requests.get(f"{API_URL}/health", timeout=3)
    if not health.ok:
        st.warning("API joignable mais en erreur")
        st.stop()
    st.success("API opérationnelle")

    info = requests.get(f"{API_URL}/model-info", timeout=3).json()
except requests.exceptions.ConnectionError:
    st.error("API inaccessible — lancez le service FastAPI (`docker compose up -d`)")
    st.stop()

metrics = info["metrics"]
col1, col2, col3, col4 = st.columns(4)
col1.metric("Modèle en production", info["model_used"])
col2.metric("Seuil de décision", f"{info['threshold']:.0%}")
col3.metric("Recall (classe panne)", f"{metrics['recall']:.1%}")
col4.metric("PR-AUC", f"{metrics['pr_auc']:.3f}")

st.caption(
    "Le recall mesure la part des pannes réelles correctement détectées — la métrique "
    "prioritaire ici puisqu'une panne non détectée coûte plus cher qu'une fausse alerte."
)

st.subheader("Principaux facteurs de risque (vue globale)")
top_features = sorted(info["feature_importance"]["native"], key=lambda f: f["importance"], reverse=True)[:3]
for feature in top_features:
    st.write(f"- **{feature['feature']}**")

st.page_link("pages/predict.py", label="Simuler un scénario machine →")
st.page_link("pages/model_comparison.py", label="Voir la comparaison détaillée des modèles →")
