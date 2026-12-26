"""Learned router inference (#15): TF-IDF + logistic regression, served
in pure Python from a versioned JSON artifact.

Training happens offline (`evals/train_router.py`, scikit-learn); the
gateway only loads weights, so serving has no ML dependency and the
artifact is reviewable in a diff. The risk guardrail from the rules
router still applies: risk-flagged requests always go to frontier,
whatever the model predicts. If the artifact is missing or corrupt,
loading raises and the gateway falls back to the rules router.

Train/serve skew is guarded by sharing the exact tokenisation and
TF-IDF transform here with the training script, and by a test that
compares served predictions against the scikit-learn pipeline.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

from app.policy import Policy
from app.providers import ProviderMessage
from app.router import RouteDecision, extract_features

# Same token pattern as scikit-learn's TfidfVectorizer default.
_TOKEN = re.compile(r"(?u)\b\w\w+\b")
DEFAULT_ARTIFACT_PATH = (
    Path(__file__).resolve().parent.parent
    / "evals"
    / "artifacts"
    / "learned_router-v1.json"
)


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def ngrams(tokens: list[str]) -> list[str]:
    return tokens + [f"{a} {b}" for a, b in zip(tokens, tokens[1:], strict=False)]


class LearnedRouterError(RuntimeError):
    """Raised when the learned-router artifact cannot be loaded."""


class LearnedRouter:
    def __init__(self, artifact: dict, policy: Policy) -> None:
        try:
            self.version = artifact["version"]
            self.classes: list[str] = artifact["classes"]
            self.vocabulary: dict[str, int] = artifact["vocabulary"]
            self.idf: list[float] = artifact["idf"]
            self.coef: list[list[float]] = artifact["coef"]
            self.intercept: list[float] = artifact["intercept"]
        except (KeyError, TypeError) as exc:
            raise LearnedRouterError(f"Invalid learned router artifact: {exc}") from exc
        if len(self.coef) != len(self.classes) or len(self.idf) != len(self.vocabulary):
            raise LearnedRouterError("Learned router artifact shape mismatch")
        self._policy = policy

    @classmethod
    def from_path(cls, path: Path | str | None, policy: Policy) -> LearnedRouter:
        artifact_path = Path(path) if path else DEFAULT_ARTIFACT_PATH
        try:
            artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise LearnedRouterError(
                f"Cannot load learned router artifact {artifact_path}: {exc}"
            ) from exc
        return cls(artifact, policy)

    def _tfidf(self, text: str) -> dict[int, float]:
        counts = Counter(
            gram for gram in ngrams(tokenize(text)) if gram in self.vocabulary
        )
        vector: dict[int, float] = {}
        for gram, count in counts.items():
            index = self.vocabulary[gram]
            # sublinear_tf, matching the training vectorizer
            vector[index] = (1.0 + math.log(count)) * self.idf[index]
        norm = math.sqrt(sum(v * v for v in vector.values())) or 1.0
        return {index: value / norm for index, value in vector.items()}

    def predict_tier(self, text: str) -> str:
        vector = self._tfidf(text)
        scores = []
        for class_index in range(len(self.classes)):
            score = self.intercept[class_index] + sum(
                self.coef[class_index][index] * value
                for index, value in vector.items()
            )
            scores.append(score)
        return self.classes[max(range(len(scores)), key=lambda i: scores[i])]

    def decide(
        self, messages: list[ProviderMessage], task_hint: str | None = None
    ) -> RouteDecision:
        features = extract_features(messages, task_hint=task_hint)
        # Safety guardrail, same as rules: risk always goes frontier.
        if features.risk_flags:
            tier = "frontier"
            reason = f"risk flags: {','.join(features.risk_flags)} (learned guardrail)"
        else:
            text = "\n".join(message.content for message in messages)
            tier = self.predict_tier(text)
            reason = f"learned router {self.version} (tf-idf+logreg)"
        return RouteDecision(
            tier=tier,
            model=self._policy.tier(tier).model,
            reason=reason,
            features=features,
        )
