import joblib
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import GradientBoostingClassifier

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


def get_models() -> dict:
    """Mêmes 3 modèles et mêmes hyperparamètres que les notebooks
    d'expérimentation (Régression_logistique_Sujet_1, SVC_Sujet_1,
    Gradient_Boosting_Sujet_1), pour que le pipeline productif reproduise
    exactement ce qui a été validé. `probability=True` est ajouté au SVC
    (absent du notebook) car l'API a besoin d'une probabilité, pas
    seulement d'une classe prédite."""
    return {
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced"),
        "svm": SVC(kernel="rbf", random_state=0, probability=True),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=4,
            min_samples_leaf=10,
            subsample=0.8,
            max_features=None,
            random_state=42,
            n_iter_no_change=15,
            validation_fraction=0.1,
            tol=1e-4,
        ),
    }


def save_artifact(obj, name: str) -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(obj, MODELS_DIR / f"{name}.pkl")


def load_artifact(name: str):
    return joblib.load(MODELS_DIR / f"{name}.pkl")
