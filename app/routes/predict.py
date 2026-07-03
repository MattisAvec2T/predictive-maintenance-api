from fastapi import APIRouter, HTTPException
from app.schemas.prediction import PredictionInput, PredictionOutput
from app.services.model_service import model_service

predict_router = APIRouter(prefix="/predict", tags=["predict"])


@predict_router.post("", response_model=PredictionOutput)
def predict(payload: PredictionInput):
    if not model_service.is_loaded():
        raise HTTPException(status_code=503, detail="Modèle non chargé — entraînez le pipeline (scripts/train.py)")

    result = model_service.predict(payload.model_dump())
    return PredictionOutput(**result)
