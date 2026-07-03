from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance


def native_importance_df(model, feature_names) -> Optional[pd.DataFrame]:
    """Importance native (Gini pour les arbres, |coefficient| pour les modèles
    linéaires). `model` peut être un estimateur nu ou un Pipeline imblearn
    (sampler + modèle) : on va chercher l'estimateur final dans ce cas."""
    estimator = model.named_steps["model"] if hasattr(model, "named_steps") else model
    if hasattr(estimator, "feature_importances_"):
        values = estimator.feature_importances_
    elif hasattr(estimator, "coef_"):
        values = np.abs(estimator.coef_).ravel()
    else:
        return None
    return (
        pd.DataFrame({"feature": feature_names, "importance": values})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def permutation_importance_df(model, X, y, n_repeats: int = 10) -> pd.DataFrame:
    """Importance par permutation (agnostique au modèle) : mesure la chute de
    PR-AUC quand une feature est mélangée. Recommandée par les consignes
    car elle fonctionne quel que soit l'algorithme retenu."""
    result = permutation_importance(
        model, X, y, n_repeats=n_repeats, random_state=42, scoring="average_precision",
    )
    return (
        pd.DataFrame({
            "feature": X.columns,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        })
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )


def save_feature_importance(native_df, permutation_df: pd.DataFrame, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "native": native_df.to_dict(orient="records") if native_df is not None else [],
        "permutation": permutation_df.to_dict(orient="records"),
    }
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def explain_instance(model, background: pd.DataFrame, X_row: pd.DataFrame, top_n: int = 3) -> list[dict]:
    """Explicabilité locale : les `top_n` features qui ont le plus contribué à la
    prédiction pour cette observation précise (vision micro, complémentaire de
    la feature importance globale). Utilise l'API générique `shap.Explainer`
    (sélectionne automatiquement l'algorithme adapté au modèle final)."""
    explainer = shap.Explainer(model.predict_proba, background)
    explanation = explainer(X_row)
    values = explanation.values[0]
    if values.ndim > 1:
        values = values[:, -1]  # contribution à la probabilité de la classe positive

    contributions = sorted(zip(X_row.columns, values), key=lambda item: abs(item[1]), reverse=True)[:top_n]
    return [
        {
            "feature": feature,
            "contribution": float(value),
            "direction": "augmente le risque" if value > 0 else "diminue le risque",
        }
        for feature, value in contributions
    ]
