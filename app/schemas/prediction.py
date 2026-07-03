from typing import List

from pydantic import BaseModel, Field


class PredictionInput(BaseModel):
    vibration_rms: float = Field(..., ge=0, json_schema_extra={"example": 0.45})
    temperature_motor: float = Field(..., ge=-50, le=300, json_schema_extra={"example": 72.3})
    current_phase_avg: float = Field(..., ge=0, json_schema_extra={"example": 12.1})
    pressure_level: float = Field(..., ge=0, json_schema_extra={"example": 3.2})
    rpm: float = Field(..., ge=0, json_schema_extra={"example": 1500.0})
    hours_since_maintenance: float = Field(..., ge=0, json_schema_extra={"example": 120.0})
    ambient_temp: float = Field(..., ge=-50, le=100, json_schema_extra={"example": 22.5})
    operating_mode: str = Field(..., json_schema_extra={"example": "normal"})
    machine_type: str = Field(..., json_schema_extra={"example": "pump"})


class FactorContribution(BaseModel):
    feature: str
    contribution: float
    direction: str


class PredictionOutput(BaseModel):
    failure_within_24h: bool
    probability: float
    threshold_used: float
    risk_level: str
    model_used: str
    top_factors: List[FactorContribution]
