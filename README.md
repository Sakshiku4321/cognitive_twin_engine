# Cognitive Twin Engine

A polished decision prediction project that simulates a user’s likely choice using personal history, priorities, and probabilistic reasoning.

## What it does

- Accepts decision history, trait weights, and scenario options
- Builds a behavior embedding from your past choices
- Scores options by similarity, risk alignment, priority matching, and momentum
- Uses Monte Carlo simulation for outcome probabilities
- Returns a recommended choice, confidence, utility, and narrative

## Run locally

1. Create a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Start the server:

```powershell
uvicorn src.app:app --reload
```

4. Open the app:

Visit `http://127.0.0.1:8000`

## API endpoints

- `GET /` → demo website
- `GET /sample` → sample input payload
- `POST /predict` → decision prediction API

## Project files

- `src/app.py` — FastAPI backend and web routes
- `src/engine.py` — decision embedding, scoring, and Monte Carlo simulation
- `src/models.py` — request and response schema definitions
- `static/index.html` — interactive demo web UI
- `tests/test_engine.py` — engine validation test

## Why this project is strong

- Not a generic chatbot: it models decisions and preferences
- Uses math, probability, and history to make predictions
- Outputs measurable metrics, not just vague recommendations
- Includes a complete working demo website

## Extending the project

- Add LLM reasoning for narrative explanations
- Store user profiles and feedback in a database
- Add multi-step plan simulation or “what-if” analysis
- Use a vector database for richer historical embedding
