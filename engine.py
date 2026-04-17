from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List
import math
import random

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler


@dataclass
class DecisionRecord:
    context: str
    chosen_option: str
    outcome: str
    risk_tolerance: float
    emotional_state: str
    confidence: float

    def narrative(self) -> str:
        return (
            f"{self.context}. Chose {self.chosen_option} and outcome was {self.outcome}. "
            f"Risk tolerance {self.risk_tolerance:.2f}. Emotion {self.emotional_state}."
        )


@dataclass
class BehaviorProfile:
    records: List[DecisionRecord]
    priorities: Dict[str, float]
    biases: Dict[str, float]

    def average_risk(self) -> float:
        if not self.records:
            return 0.5
        return float(sum(r.risk_tolerance for r in self.records) / len(self.records))

    def risk_std(self) -> float:
        if len(self.records) < 2:
            return 0.12
        return float(np.std([r.risk_tolerance for r in self.records], ddof=0))

    def exposure_text(self) -> str:
        record_text = " ".join(r.narrative() for r in self.records)
        priority_text = " ".join(
            f"{name} priority {score:.2f}" for name, score in self.priorities.items()
        )
        bias_text = " ".join(f"{name} bias {score:.2f}" for name, score in self.biases.items())
        return " ".join([record_text, priority_text, bias_text]).strip()

    def normalized_traits(self) -> np.ndarray:
        keys = sorted(set(self.priorities.keys()) | set(self.biases.keys()))
        numeric = []
        for key in keys:
            numeric.append(self.priorities.get(key, 0.0))
            numeric.append(self.biases.get(key, 0.0))
        if not numeric:
            return np.array([0.5, 0.5], dtype=float)
        return np.array(numeric, dtype=float)


@dataclass
class DecisionOption:
    label: str
    description: str
    risk: float

    def narrative(self) -> str:
        return f"{self.label}: {self.description}. Risk level {self.risk:.2f}."


@dataclass
class PredictionOutcome:
    label: str
    probability: float
    expected_confidence: float
    utility: float
    narrative: str


class DecisionEmbedder:
    def __init__(self) -> None:
        self.vectorizer = TfidfVectorizer(max_features=300, stop_words="english")
        self.scaler = MinMaxScaler()
        self.fitted = False

    def fit(self, profile: BehaviorProfile) -> None:
        texts = [profile.exposure_text()]
        self.vectorizer.fit(texts)
        numeric = profile.normalized_traits().reshape(1, -1)
        self.scaler.fit(numeric)
        self.fitted = True

    def embed_profile(self, profile: BehaviorProfile) -> np.ndarray:
        if not self.fitted:
            self.fit(profile)
        text_vec = self.vectorizer.transform([profile.exposure_text()]).toarray()[0]
        numeric = profile.normalized_traits().reshape(1, -1)
        numeric_scaled = self.scaler.transform(numeric)[0]
        combined = np.concatenate([text_vec, numeric_scaled])
        return self._normalize(combined)

    def embed_scenario_option(
        self, profile: BehaviorProfile, scenario: str, option: DecisionOption
    ) -> np.ndarray:
        if not self.fitted:
            self.fit(profile)
        text = f"{scenario}. {option.narrative()} {profile.exposure_text()}"
        text_vec = self.vectorizer.transform([text]).toarray()[0]
        numeric = np.full(profile.normalized_traits().shape, option.risk, dtype=float)
        combined = np.concatenate([text_vec, numeric])
        return self._normalize(combined)

    @staticmethod
    def _normalize(vector: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(vector)
        if norm == 0 or math.isnan(norm):
            return np.ones_like(vector) * 0.5
        return vector / norm


class ProbabilisticSimulator:
    def __init__(self, embedder: DecisionEmbedder) -> None:
        self.embedder = embedder

    def _text_similarity(
        self, profile_vec: np.ndarray, scenario_vec: np.ndarray
    ) -> float:
        return float(cosine_similarity([profile_vec], [scenario_vec])[0, 0])

    def _priority_alignment(
        self, scenario: str, option: DecisionOption, priorities: Dict[str, float]
    ) -> float:
        text = f"{scenario} {option.description} {option.label}".lower()
        score = 0.0
        total = sum(abs(value) for value in priorities.values()) or 1.0
        for key, weight in priorities.items():
            if key.lower() in text:
                score += abs(weight)
        return min(1.0, score / total)

    def _bias_adjustment(self, biases: Dict[str, float]) -> float:
        adjustment = 0.0
        if "loss_aversion" in biases:
            adjustment -= 0.03 * biases["loss_aversion"]
        if "optimism" in biases:
            adjustment += 0.04 * biases["optimism"]
        return max(-0.10, min(0.10, adjustment))

    def _emotion_adjustment(self, profile: BehaviorProfile) -> float:
        states = " ".join(r.emotional_state.lower() for r in profile.records)
        if any(token in states for token in ["anxious", "worried", "stressed", "hesitant"]):
            return -0.03
        if any(token in states for token in ["confident", "excited", "optimistic", "determined"]):
            return 0.03
        return 0.0

    def _momentum_score(self, profile: BehaviorProfile, option: DecisionOption) -> float:
        if not profile.records:
            return 0.15
        matches = 0
        for record in profile.records:
            if option.label.lower() in record.chosen_option.lower() or record.chosen_option.lower() in option.label.lower():
                matches += 1
        return min(1.0, (matches / len(profile.records)) + 0.15)

    def _score_option(
        self,
        profile: BehaviorProfile,
        scenario: str,
        option: DecisionOption,
    ) -> float:
        profile_vec = self.embedder.embed_profile(profile)
        scenario_vec = self.embedder.embed_scenario_option(profile, scenario, option)
        similarity = self._text_similarity(profile_vec, scenario_vec)
        risk_alignment = 1.0 - abs(profile.average_risk() - option.risk)
        priority_score = self._priority_alignment(scenario, option, profile.priorities)
        momentum = self._momentum_score(profile, option)
        bias_adj = self._bias_adjustment(profile.biases)
        emotion_adj = self._emotion_adjustment(profile)
        base = (
            0.44 * similarity
            + 0.24 * risk_alignment
            + 0.18 * priority_score
            + 0.14 * momentum
        )
        score = base + bias_adj + emotion_adj
        return float(min(1.0, max(0.0, score)))

    def _monte_carlo_distribution(
        self,
        profile: BehaviorProfile,
        scenario: str,
        options: List[DecisionOption],
        runs: int = 1000,
    ) -> Dict[str, int]:
        counts: Dict[str, int] = {option.label: 0 for option in options}
        base_scores = {
            option.label: self._score_option(profile, scenario, option)
            for option in options
        }
        noise_std = max(0.06, profile.risk_std() * 0.75)

        for _ in range(runs):
            adjusted_scores = {}
            for option in options:
                noise = random.gauss(0, noise_std)
                adjusted = base_scores[option.label] + noise * (1.0 - option.risk)
                adjusted_scores[option.label] = max(0.0, min(1.0, adjusted))
            chosen = max(adjusted_scores, key=adjusted_scores.get)
            counts[chosen] += 1
        return counts

    def simulate(
        self,
        profile: BehaviorProfile,
        scenario: str,
        options: List[DecisionOption],
        runs: int = 1000,
    ) -> List[PredictionOutcome]:
        if not options:
            raise ValueError("At least one option is required to simulate a decision.")
        distribution = self._monte_carlo_distribution(profile, scenario, options, runs=runs)
        summary_scores = {
            option.label: self._score_option(profile, scenario, option)
            for option in options
        }
        outcomes: List[PredictionOutcome] = []
        for option in options:
            probability = float(distribution[option.label] / runs)
            score = float(summary_scores[option.label])
            expected_confidence = float(min(1.0, max(0.15, 0.35 + score * 0.55)))
            utility = float(min(1.0, max(0.0, score * 0.72 + (1.0 - option.risk) * 0.28)))
            narrative = (
                f"Match {score:.2f}, risk alignment {(1.0 - abs(profile.average_risk() - option.risk)):.2f}, "
                f"utility {utility:.2f}."
            )
            outcomes.append(
                PredictionOutcome(
                    label=option.label,
                    probability=probability,
                    expected_confidence=expected_confidence,
                    utility=utility,
                    narrative=narrative,
                )
            )
        return sorted(outcomes, key=lambda item: item.probability, reverse=True)


class DecisionSimulator:
    def __init__(self) -> None:
        self.embedder = DecisionEmbedder()
        self.simulator = ProbabilisticSimulator(self.embedder)

    def predict(
        self,
        records: List[DecisionRecord],
        priorities: Dict[str, float],
        biases: Dict[str, float],
        scenario: str,
        options: List[DecisionOption],
        runs: int = 1000,
    ) -> Dict[str, object]:
        profile = BehaviorProfile(records=records, priorities=priorities, biases=biases)
        outcomes = self.simulator.simulate(profile, scenario, options, runs=runs)
        if not outcomes:
            raise ValueError("No outcomes were produced by the simulation.")
        recommended = outcomes[0]
        summary = (
            f"Predicted {recommended.label} with {(float(recommended.probability) * 100):.1f}% likelihood "
            f"and confidence {(float(recommended.expected_confidence) * 100):.0f}%."
        )
        return {
            "recommended_choice": recommended.label,
            "confidence": float(recommended.expected_confidence),
            "probabilities": outcomes,
            "summary": summary,
        }
