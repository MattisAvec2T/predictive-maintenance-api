from fastapi.testclient import TestClient

from app.main import app
from app.services import model_service as model_service_module

client = TestClient(app)

VALID_PAYLOAD = {
    "vibration_rms": 0.45, "temperature_motor": 72.3, "current_phase_avg": 12.1,
    "pressure_level": 3.2, "rpm": 1500.0, "hours_since_maintenance": 120.0,
    "ambient_temp": 22.5, "operating_mode": "normal", "machine_type": "pump",
}


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_missing_field():
    response = client.post("/predict", json={"vibration_rms": 0.5})
    assert response.status_code == 422
    assert response.json()["success"] is False


def test_predict_out_of_range_field():
    payload = {**VALID_PAYLOAD, "vibration_rms": -1}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_service_unavailable(monkeypatch):
    monkeypatch.setattr(model_service_module.model_service, "model", None)
    response = client.post("/predict", json=VALID_PAYLOAD)
    assert response.status_code == 503
    assert response.json()["success"] is False


def test_predict_valid_payload(monkeypatch):
    monkeypatch.setattr(model_service_module.model_service, "model", object())
    monkeypatch.setattr(model_service_module.model_service, "preprocessor", object())
    monkeypatch.setattr(
        model_service_module.model_service,
        "predict",
        lambda features: {
            "failure_within_24h": True,
            "probability": 0.91,
            "threshold_used": 0.42,
            "risk_level": "Élevé",
            "model_used": "gradient_boosting",
            "top_factors": [
                {"feature": "temperature_motor", "contribution": 0.5, "direction": "augmente le risque"},
            ],
        },
    )
    response = client.post("/predict", json=VALID_PAYLOAD)
    assert response.status_code == 200
    body = response.json()
    assert body["failure_within_24h"] is True
    assert body["model_used"] == "gradient_boosting"
    assert body["top_factors"][0]["feature"] == "temperature_motor"


def test_model_info(monkeypatch):
    monkeypatch.setattr(model_service_module.model_service, "model", object())
    monkeypatch.setattr(model_service_module.model_service, "preprocessor", object())
    monkeypatch.setattr(
        model_service_module.model_service,
        "get_model_info",
        lambda: {
            "model_used": "gradient_boosting", "threshold": 0.42,
            "metrics": {"recall": 0.97}, "feature_importance": {"native": [], "permutation": []},
        },
    )
    response = client.get("/model-info")
    assert response.status_code == 200
    assert response.json()["model_used"] == "gradient_boosting"


def test_models_compare(monkeypatch):
    monkeypatch.setattr(model_service_module.model_service, "model", object())
    monkeypatch.setattr(model_service_module.model_service, "preprocessor", object())
    monkeypatch.setattr(
        model_service_module.model_service,
        "get_comparison",
        lambda: {"gradient_boosting": {"tuned": {"recall": 0.97}}},
    )
    response = client.get("/models/compare")
    assert response.status_code == 200
    assert "gradient_boosting" in response.json()
