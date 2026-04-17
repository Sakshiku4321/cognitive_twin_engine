import pytest

from src.engine import DecisionOption, DecisionRecord, DecisionSimulator


def test_simulator_produces_valid_outcomes():
    records = [
        DecisionRecord(
            context="Accepted a startup role despite uncertainty",
            chosen_option="startup",
            outcome="gained rapid growth",
            risk_tolerance=0.75,
            emotional_state="excited",
            confidence=0.85,
        ),
        DecisionRecord(
            context="Negotiated compensation instead of taking the first offer",
            chosen_option="negotiate",
            outcome="received a better package",
            risk_tolerance=0.55,
            emotional_state="confident",
            confidence=0.75,
        ),
    ]

    simulator = DecisionSimulator()
    result = simulator.predict(
        records=records,
        priorities={"career": 0.9, "income": 0.7},
        biases={"optimism": 0.5, "loss_aversion": 0.3},
        scenario="Should I accept a remote senior engineering job with moderate pay growth?",
        options=[
            DecisionOption(label="Accept", description="Take the new role.", risk=0.45),
            DecisionOption(label="Wait", description="Stay in place and revisit later.", risk=0.18),
            DecisionOption(label="Negotiate", description="Ask for better terms.", risk=0.40),
        ],
        runs=200,
    )

    assert "recommended_choice" in result
    assert 0.0 <= result["confidence"] <= 1.0
    assert len(result["probabilities"]) == 3
    assert sum(item.probability for item in result["probabilities"]) == pytest.approx(1.0, rel=1e-3)
    assert all(0.0 <= item.utility <= 1.0 for item in result["probabilities"])
