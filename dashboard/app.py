import streamlit as st

st.set_page_config(
    page_title="Maintenance Prédictive",
    page_icon="⚙️",
    layout="wide",
)

pages = {
    "Accueil": [st.Page("pages/home.py", title="Vue d'ensemble")],
    "Prédiction": [st.Page("pages/predict.py", title="Simuler un scénario")],
    "Modèles": [st.Page("pages/model_comparison.py", title="Comparaison des modèles")],
}

pg = st.navigation(pages)
pg.run()
