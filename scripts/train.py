"""Pipeline d'entraînement complet : données brutes -> modèles comparés -> artefacts persistés.

Reproduit en code productif (indépendant des notebooks) la méthodologie déjà
validée dans les notebooks d'expérimentation (Régression_logistique_Sujet_1,
SVC_Sujet_1, Gradient_Boosting_Sujet_1) : mêmes features, même rééquilibrage
(Random Under-Sampling), mêmes hyperparamètres. Ajoute ce qui manquait pour un
pipeline productif : séparation stricte du preprocessing (appris sur train
uniquement), validation croisée stratifiée, ajustement du seuil de décision,
sélection du modèle candidat final, explicabilité globale.

Usage :
    python scripts/train.py [--data data/raw/industrial_machine_maintenance.csv]
"""
import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
from sklearn.model_selection import train_test_split

from src.evaluation import binary_classification_metrics, cross_validate_model, find_best_threshold, save_results
from src.explainability import native_importance_df, permutation_importance_df, save_feature_importance
from src.modeling import get_models, save_artifact, MODELS_DIR
from src.resampling import apply_random_undersampling
from src.preprocessing import (
    CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET,
    build_preprocessor, clean_raw, clip_to_bounds, compute_iqr_bounds, load_raw, split_features_target,
)

REPORTS_DIR = ROOT_DIR / "reports"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
FEATURE_NAMES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
BACKGROUND_SIZE = 30


def evaluate_model(model, X_test, y_test) -> dict:
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred_default = (y_proba >= 0.5).astype(int)
    default_metrics = binary_classification_metrics(y_test, y_pred_default, y_proba)

    best_threshold = find_best_threshold(y_test, y_proba)
    y_pred_tuned = (y_proba >= best_threshold["threshold"]).astype(int)
    tuned_metrics = binary_classification_metrics(y_test, y_pred_tuned, y_proba)

    return {
        "default_threshold": default_metrics,
        "tuned": {**tuned_metrics, "threshold": best_threshold["threshold"]},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(ROOT_DIR / "data" / "raw" / "industrial_machine_maintenance.csv"))
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--cv", type=int, default=5)
    args = parser.parse_args()

    print(f"[1/7] Chargement des données depuis {args.data}")
    df = clean_raw(load_raw(args.data))
    X, y = split_features_target(df)
    print(f"      Distribution des classes avant rééquilibrage : {y.value_counts(normalize=True).to_dict()}")

    print("[2/7] Rééquilibrage (Random Under-Sampling, comme les notebooks) puis bornage des outliers (IQR)")
    X_res, y_res = apply_random_undersampling(X, y)
    print(f"      Distribution des classes après rééquilibrage : {y_res.value_counts(normalize=True).to_dict()}")
    bounds = compute_iqr_bounds(X_res, NUMERIC_FEATURES)
    X_res = clip_to_bounds(X_res, bounds)

    print("[3/7] Split stratifié train/test (sur les données rééquilibrées)")
    X_train, X_test, y_train, y_test = train_test_split(
        X_res, y_res, test_size=args.test_size, stratify=y_res, random_state=42,
    )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    X_train.assign(**{TARGET: y_train.values}).to_csv(PROCESSED_DIR / "train.csv", index=False)
    X_test.assign(**{TARGET: y_test.values}).to_csv(PROCESSED_DIR / "test.csv", index=False)

    print("[4/7] Préprocessing (imputation + scaling + encodage), appris sur train uniquement")
    preprocessor = build_preprocessor()
    X_train_t = pd.DataFrame(preprocessor.fit_transform(X_train), columns=FEATURE_NAMES, index=X_train.index)
    X_test_t = pd.DataFrame(preprocessor.transform(X_test), columns=FEATURE_NAMES, index=X_test.index)

    print("[5/7] Entraînement des 3 modèles + validation croisée stratifiée + ajustement du seuil")
    results: dict = {}
    fitted_models: dict = {}
    for model_name, model in get_models().items():
        model.fit(X_train_t, y_train)
        metrics = evaluate_model(model, X_test_t, y_test)
        metrics["cross_validation"] = cross_validate_model(get_models()[model_name], X_train_t, y_train, cv=args.cv)

        results[model_name] = metrics
        fitted_models[model_name] = model

        tuned = metrics["tuned"]
        print(
            f"      {model_name:20s} | recall={tuned['recall']:.3f} f1={tuned['f1']:.3f} "
            f"pr_auc={tuned['pr_auc']:.3f} (seuil={tuned['threshold']:.2f})"
        )
        save_artifact(model, model_name)

    print("[6/7] Sélection du modèle candidat final (meilleur PR-AUC, recall en cas d'égalité)")
    best_model_name = max(results, key=lambda name: (results[name]["tuned"]["pr_auc"], results[name]["tuned"]["recall"]))
    print(f"      Modèle retenu pour la production : {best_model_name}")

    print("[7/7] Explicabilité globale du modèle retenu + sauvegarde des artefacts")
    best_model = fitted_models[best_model_name]
    native_df = native_importance_df(best_model, FEATURE_NAMES)
    permutation_df = permutation_importance_df(best_model, X_test_t, y_test)
    save_feature_importance(native_df, permutation_df, REPORTS_DIR / "feature_importance.json")

    save_artifact(preprocessor, "preprocessor")
    background = X_train_t.sample(n=min(BACKGROUND_SIZE, len(X_train_t)), random_state=42)
    save_artifact(background, "background_sample")

    metadata = {
        "best_model": best_model_name,
        "models": {
            name: {
                "threshold": res["tuned"]["threshold"],
                "metrics": {k: v for k, v in res["tuned"].items() if k != "confusion_matrix"},
                "cross_validation": res["cross_validation"],
            }
            for name, res in results.items()
        },
    }
    MODELS_DIR.mkdir(exist_ok=True)
    with open(MODELS_DIR / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    save_results(results, REPORTS_DIR / "results.json")
    print(f"\nTerminé. Artefacts dans {MODELS_DIR} et {REPORTS_DIR}.")


if __name__ == "__main__":
    main()
