import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
)
from sklearn.model_selection import StratifiedKFold, cross_validate


def binary_classification_metrics(y_true, y_pred, y_proba=None) -> dict:
    """Métriques centrées sur la classe positive (panne) : en contexte
    industriel déséquilibré, l'accuracy seule masque les faux négatifs."""
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "recall": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "f1": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
    if y_proba is not None:
        metrics["roc_auc"] = roc_auc_score(y_true, y_proba)
        metrics["pr_auc"] = average_precision_score(y_true, y_proba)
    return metrics


def find_best_threshold(y_true, y_proba, metric: str = "f1") -> dict:
    """Balaie les seuils de décision (le défaut 0.5 n'est pas optimal en cas
    de déséquilibre) et retient celui qui maximise le F1 sur la classe positive."""
    thresholds = np.arange(0.05, 0.96, 0.01)
    best = {"threshold": 0.5, "f1": -1.0, "precision": 0.0, "recall": 0.0}
    for t in thresholds:
        y_pred = (y_proba >= t).astype(int)
        f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
        if f1 > best["f1"]:
            best = {
                "threshold": float(t),
                "f1": float(f1),
                "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
                "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
            }
    return best


def cross_validate_model(model, X, y, cv: int = 5) -> dict:
    """Validation croisée stratifiée : préserve les proportions de classes
    dans chaque fold, indispensable sur un jeu déséquilibré."""
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    scores = cross_validate(
        model, X, y, cv=skf,
        scoring=["recall", "f1", "average_precision"],
    )
    return {
        "recall_mean": float(np.mean(scores["test_recall"])),
        "recall_std": float(np.std(scores["test_recall"])),
        "f1_mean": float(np.mean(scores["test_f1"])),
        "f1_std": float(np.std(scores["test_f1"])),
        "pr_auc_mean": float(np.mean(scores["test_average_precision"])),
        "pr_auc_std": float(np.std(scores["test_average_precision"])),
    }


def compare_models(results: dict) -> pd.DataFrame:
    return pd.DataFrame(results).T


def save_results(results: dict, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=2)


def load_results(path: str) -> dict:
    with open(path) as f:
        return json.load(f)
