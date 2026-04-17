from typing import Dict, List
from pydantic import BaseModel, Field


class DecisionRecordModel(BaseModel):
    context: str = Field(..., description="Short summary of the decision context")
    chosen_option: str
    outcome: str
    risk_tolerance: float = Field(..., ge=0.0, le=1.0)
    emotional_state: str = Field(..., example="cautious")
    confidence: float = Field(..., ge=0.0, le=1.0)


class ProfileTraits(BaseModel):
    priorities: Dict[str, float] = Field(default_factory=dict)
    biases: Dict[str, float] = Field(default_factory=dict)


class PredictionOption(BaseModel):
    label: str
    description: str
    risk: float = Field(..., ge=0.0, le=1.0)


class SimulationRequest(BaseModel):
    records: List[DecisionRecordModel]
    traits: ProfileTraits
    scenario: str
    options: List[PredictionOption]
    future_horizon_months: int = Field(default=12, ge=1, le=60)
    runs: int = Field(default=1000, ge=100, le=5000)


class ActionProbability(BaseModel):
    label: str
    probability: float
    expected_confidence: float
    utility: float
    narrative: str


class PredictionResponse(BaseModel):
    recommended_choice: str
    confidence: float
    probabilities: List[ActionProbability]
    summary: str
