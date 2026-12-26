"""Synthetic tier providers for offline eval runs (#12).

These are NOT models. Each synthetic provider answers a dataset item
correctly with a tier/difficulty-dependent probability (a made-up
quality model, seeded for reproducibility), returns a wrong or
malformed answer otherwise, occasionally errors, and reports simulated
latency. They exist so the runner, cascade, scoring, and chart can be
exercised end-to-end in CI with zero external calls.

Every number produced with these providers is synthetic and must be
labelled as such; it says nothing about any real model's quality.
"""

from __future__ import annotations

import hashlib
import json

from app.providers import (
    CompletionRequest,
    CompletionResult,
    ProviderServerError,
    TokenUsage,
)
from evals.dataset import DatasetItem

# Synthetic quality model: P(correct answer) by tier and difficulty.
SUCCESS_PROBABILITY = {
    "cheap": {"easy": 0.92, "medium": 0.78, "hard": 0.55},
    "mid": {"easy": 0.97, "medium": 0.90, "hard": 0.75},
    "frontier": {"easy": 0.99, "medium": 0.96, "hard": 0.88},
}
# Synthetic provider-error probability per attempt.
ERROR_PROBABILITY = {"cheap": 0.01, "mid": 0.005, "frontier": 0.002}
# Simulated median latency per tier, milliseconds.
BASE_LATENCY_MS = {"cheap": 120.0, "mid": 450.0, "frontier": 1100.0}


def _uniform(*parts: object) -> float:
    digest = hashlib.sha256(":".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def correct_answer(item: DatasetItem) -> str:
    expected = item.expected
    if expected.type == "json":
        payload = {key: expected.values.get(key, "") for key in expected.required_keys}
        return json.dumps(payload)
    if expected.type == "numeric":
        return f"The answer is {expected.value:g}."
    if expected.type == "contains":
        return "Answer: " + ", ".join(expected.must_contain) + "."
    return "Thank you for writing in. " + " ".join(
        f"This covers {keyword}." for keyword in expected.keywords
    )


def wrong_answer(item: DatasetItem) -> str:
    expected = item.expected
    if expected.type == "json":
        # Malformed JSON: the deterministic verifier catches this, which
        # is exactly what cascade escalation exists for.
        return '{"answer": "broken", '
    if expected.type == "numeric":
        assert expected.value is not None
        return f"The answer is {expected.value * 2 + 7:g}."
    return "Here is a general response that does not address the specifics."


class SyntheticProvider:
    """Deterministic synthetic provider for one tier. Not a real model."""

    def __init__(self, tier: str, items_by_prompt: dict[str, DatasetItem],
                 seed: int = 42) -> None:
        self.name = f"synthetic-{tier}"
        self.model = f"synthetic-{tier}"
        self.tier = tier
        self._items = items_by_prompt
        self._seed = seed
        self.calls: list[CompletionRequest] = []

    async def complete(self, request: CompletionRequest) -> CompletionResult:
        self.calls.append(request)
        prompt = next(
            (m.content for m in reversed(request.messages) if m.role == "user"), ""
        )
        item = self._items.get(prompt)
        if item is None:
            raise ProviderServerError("synthetic provider: unknown prompt")
        if _uniform(self._seed, item.id, self.tier, "error") < ERROR_PROBABILITY[self.tier]:
            raise ProviderServerError(f"{self.name} simulated 503", status_code=503)
        success = (
            _uniform(self._seed, item.id, self.tier, "quality")
            < SUCCESS_PROBABILITY[self.tier][item.difficulty]
        )
        text = correct_answer(item) if success else wrong_answer(item)
        latency = BASE_LATENCY_MS[self.tier] * (
            0.7 + 0.9 * _uniform(self._seed, item.id, self.tier, "latency")
        )
        return CompletionResult(
            text=text,
            model=self.model,
            provider=self.name,
            usage=TokenUsage(
                prompt_tokens=max(1, len(prompt.split())),
                completion_tokens=max(1, len(text.split())),
            ),
            latency_ms=latency,
        )
