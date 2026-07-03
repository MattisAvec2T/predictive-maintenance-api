import os
import streamlit as st
import pandas as pd
import plotly.express as px
import requests

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.title("Comparaison des modèles")

try:
    comparison = requests.get(f"{API_URL}/models/compare", timeout=5).json()
    info = requests.get(f"{API_URL}/model-info", timeout=5).json()
except requests.exceptions.ConnectionError:
    st.error("Impossible de joindre l'API — lancez le service FastAPI")
    st.stop()

st.caption(f"Modèle retenu pour la production : **{info['model_used']}** (seuil de décision optimisé : {info['threshold']:.0%})")

rows = []
for model_name, result in comparison.items():
    tuned = result["tuned"]
    cv = result["cross_validation"]
    rows.append({
        "Modèle": model_name,
        "Recall": tuned["recall"],
        "Precision": tuned["precision"],
        "F1": tuned["f1"],
        "PR-AUC": tuned["pr_auc"],
        "ROC-AUC": tuned["roc_auc"],
        "Seuil optimal": tuned["threshold"],
        "Recall (CV, moyenne)": cv["recall_mean"],
        "F1 (CV, moyenne)": cv["f1_mean"],
    })
df = pd.DataFrame(rows).set_index("Modèle")

st.subheader("Tableau comparatif (jeu de test, seuil optimisé par modèle)")
st.dataframe(df.style.highlight_max(axis=0, color="#d4edda"), use_container_width=True)

st.subheader("Comparaison visuelle")
chart_df = df[["Recall", "Precision", "F1", "PR-AUC"]].reset_index().melt(
    id_vars="Modèle", var_name="Métrique", value_name="Score",
)
fig = px.bar(chart_df, x="Modèle", y="Score", color="Métrique", barmode="group")
st.plotly_chart(fig, use_container_width=True)

st.subheader("Importance des variables (modèle retenu)")
st.caption("Importance par permutation : perte de PR-AUC quand une variable est mélangée aléatoirement.")
importance_df = pd.DataFrame(info["feature_importance"]["permutation"])
fig_importance = px.bar(
    importance_df.sort_values("importance_mean"),
    x="importance_mean", y="feature", orientation="h",
    labels={"importance_mean": "Importance (perte de PR-AUC)", "feature": "Variable"},
)
st.plotly_chart(fig_importance, use_container_width=True)
