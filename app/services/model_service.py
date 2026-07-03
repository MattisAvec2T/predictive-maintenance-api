import json
from pathlib import Path

import joblib
import pandas as pd

from src.explainability import explain_instance
from src.preprocessing import CATEGORICAL_FEATURES, NUMERIC_FEATURES

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
REPORTS_DIR = Path(__file__).resolve().parents[2] / "reports"
FEATURE_NAMES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def _risk_level(probability: float) -> str:
    if probability < 0.3:
        return "Faible"
    if probability < 0.7:
        return "Modéré"
    return "Élevé"


class ModelService:
    def __init__(self):
        self.model = None
        self.preprocessor = None
        self.background = None
        self.model_name = None
        self.threshold = 0.5
        self.metadata = {}

    def load(self) -> None:
        with open(MODELS_DIR / "metadata.json") as f:
            self.metadata = json.load(f)

        self.model_name = self.metadata["best_model"]
        self.threshold = self.metadata["models"][self.model_name]["threshold"]

        self.preprocessor = joblib.load(MODELS_DIR / "preprocessor.pkl")
        self.model = joblib.load(MODELS_DIR / f"{self.model_name}.pkl")
        self.background = joblib.load(MODELS_DIR / "background_sample.pkl")

    def is_loaded(self) -> bool:
        return self.model is not None and self.preprocessor is not None

    def predict(self, features: dict) -> dict:
        raw_df = pd.DataFrame([features])
        X = pd.DataFrame(self.preprocessor.transform(raw_df), columns=FEATURE_NAMES)

        probability = float(self.model.predict_proba(X)[0, 1])
        prediction = probability >= self.threshold
        top_factors = explain_instance(self.model, self.background, X)

        return {
            "failure_within_24h": bool(prediction),
            "probability": probability,
            "threshold_used": self.threshold,
            "risk_level": _risk_level(probability),
            "model_used": self.model_name,
            "top_factors": top_factors,
        }

    def get_model_info(self) -> dict:
        with open(REPORTS_DIR / "feature_importance.json") as f:
            feature_importance = json.load(f)
        return {
            "model_used": self.model_name,
            "threshold": self.threshold,
            "metrics": self.metadata["models"][self.model_name]["metrics"],
            "feature_importance": feature_importance,
        }

    def get_comparison(self) -> dict:
        with open(REPORTS_DIR / "results.json") as f:
            return json.load(f)


model_service = ModelService()
