from fastapi import APIRouter, HTTPException
from app.services.model_service import model_service

models_router = APIRouter(tags=["models"])


@models_router.get("/model-info")
def model_info():
    if not model_service.is_loaded():
        raise HTTPException(status_code=503, detail="Modèle non chargé — entraînez le pipeline (scripts/train.py)")
    return model_service.get_model_info()


@models_router.get("/models/compare")
def models_compare():
    if not model_service.is_loaded():
        raise HTTPException(status_code=503, detail="Modèle non chargé — entraînez le pipeline (scripts/train.py)")
    return model_service.get_comparison()
