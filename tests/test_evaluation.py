import numpy as np

from src.evaluation import binary_classification_metrics, find_best_threshold


def test_binary_classification_metrics_focuses_on_positive_class():
    y_true = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1]  # déséquilibré, comme failure_within_24h
    y_pred = [0, 0, 0, 0, 0, 0, 0, 0, 0, 1]  # rate un vrai positif
    y_proba = [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.4, 0.8]

    metrics = binary_classification_metrics(y_true, y_pred, y_proba)

    assert metrics["accuracy"] == 0.9  # élevée malgré le faux négatif : illustre pourquoi elle est insuffisante
    assert metrics["recall"] == 0.5  # 1 vrai positif détecté sur 2
    assert 0 <= metrics["pr_auc"] <= 1
    assert 0 <= metrics["roc_auc"] <= 1


def test_find_best_threshold_improves_recall_over_default():
    y_true = np.array([0, 0, 0, 0, 1, 1])
    y_proba = np.array([0.1, 0.2, 0.3, 0.35, 0.4, 0.45])  # les positifs restent sous 0.5

    default_pred = (y_proba >= 0.5).astype(int)
    assert default_pred.sum() == 0  # au seuil par défaut, aucune panne détectée

    best = find_best_threshold(y_true, y_proba)
    tuned_pred = (y_proba >= best["threshold"]).astype(int)

    assert best["threshold"] < 0.5
    assert tuned_pred.sum() > 0
    assert best["recall"] > 0
