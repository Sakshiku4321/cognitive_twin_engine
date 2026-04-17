import json
from pathlib import Path
from typing import List

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.engine import DecisionOption, DecisionRecord, DecisionSimulator
from src.models import PredictionResponse, SimulationRequest

app = FastAPI(
    title="Cognitive Twin Engine",
    description="A decision simulation engine for personalized future choices.",
    version="0.1.0",
)

app.mount("/static", StaticFiles(directory=Path(__file__).resolve().parents[1] / "static"), name="static")

simulator = DecisionSimulator()

STATIC_INDEX = Path(__file__).resolve().parents[1] / "static" / "index.html"


@app.get("/", response_class=FileResponse)
def home() -> FileResponse:
    return FileResponse(STATIC_INDEX)


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: SimulationRequest) -> PredictionResponse:
    if not payload.options:
        raise HTTPException(status_code=400, detail="At least one option is required.")
    
    if not payload.records:
        raise HTTPException(status_code=400, detail="At least one completed decision record is required to build your profile.")

    records: List[DecisionRecord] = [
        DecisionRecord(
            context=record.context,
            chosen_option=record.chosen_option,
            outcome=record.outcome,
            risk_tolerance=record.risk_tolerance,
            emotional_state=record.emotional_state,
            confidence=record.confidence,
        )
        for record in payload.records
    ]

    options: List[DecisionOption] = [
        DecisionOption(label=option.label, description=option.description, risk=option.risk)
        for option in payload.options
    ]

    result = simulator.predict(
        records=records,
        priorities=payload.traits.priorities,
        biases=payload.traits.biases,
        scenario=payload.scenario,
        options=options,
        runs=payload.runs,
    )

    return PredictionResponse(
        recommended_choice=result["recommended_choice"],
        confidence=float(result["confidence"]),
        probabilities=[
            {
                "label": outcome.label,
                "probability": float(outcome.probability),
                "expected_confidence": float(outcome.expected_confidence),
                "utility": float(outcome.utility),
                "narrative": outcome.narrative,
            }
            for outcome in result["probabilities"]
        ],
        summary=result["summary"],
    )


@app.get("/sample")
def sample_profile() -> dict:
    sample = {
        "records": [
            {
                "context": "I chose between a stable job and a higher-risk startup role",
                "chosen_option": "startup role",
                "outcome": "ended up with a fast learning experience and stronger network",
                "risk_tolerance": 0.75,
                "emotional_state": "excited",
                "confidence": 0.88,
            },
            {
                "context": "I negotiated a 15% raise by emphasizing long-term value",
                "chosen_option": "ask for raise",
                "outcome": "received a counteroffer and a promotion path",
                "risk_tolerance": 0.55,
                "emotional_state": "determined",
                "confidence": 0.70,
            },
        ],
        "traits": {
            "priorities": {
                "career": 0.9,
                "income": 0.8,
                "stability": 0.4,
            },
            "biases": {
                "loss_aversion": 0.4,
                "optimism": 0.6,
            },
        },
        "scenario": "Should I accept a job offer that pays 20% more but requires relocating to a new city?",
        "options": [
            {
                "label": "Accept",
                "description": "Take the new job, relocate, and pursue higher growth.",
                "risk": 0.72,
            },
            {
                "label": "Decline",
                "description": "Stay in the current role to preserve stability and community.",
                "risk": 0.25,
            },
            {
                "label": "Negotiate",
                "description": "Request a relocation package and a trial period before deciding.",
                "risk": 0.48,
            },
        ],
        "future_horizon_months": 12,
        "runs": 1200,
    }
    return sample