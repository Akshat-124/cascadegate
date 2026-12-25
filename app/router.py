"""Rules-based router with explainable route decisions.

v1 routing is deliberately rules, not ML: every decision can be explained
in an interview and in one response header. Features are extracted from
the request (token length, code/math/reasoning signals, JSON requirement,
risk flags), then rules apply in a fixed precedence order:

1. Risk-flagged requests (PII/finance/medical/legal) -> frontier.
2. Hard reasoning -> frontier.
3. Code, math, structured JSON, or medium complexity -> mid.
4. Everything else (simple QA) -> cheap.

The learned router (#15) later trains on eval outcomes; this module is
its baseline and its feature extractor. Prompt text is used for feature
extraction only and never appears in reasons, headers, or logs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.policy import Policy
from app.providers import ProviderMessage

TaskType = str  # "qa" | "code" | "math" | "reasoning" | "json"
KNOWN_TASK_HINTS = {"qa", "code", "math", "reasoning", "json"}

_RISK_PATTERNS: dict[str, re.Pattern[str]] = {
    "pii": re.compile(
        r"[\w.+-]+@[\w-]+\.[\w.]+|\b\d{4}[- ]?\d{4}[- ]?\d{4}\b|"
        r"\b(password|aadhaar|ssn|social security|passport number|phone number)\b",
        re.IGNORECASE,
    ),
    "finance": re.compile(
        r"\b(invest|stock|shares|loan|mortgage|tax|bank account|portfolio|"
        r"interest rate|credit card)\b",
        re.IGNORECASE,
    ),
    "medical": re.compile(
        r"\b(symptom|diagnos\w*|medicine|disease|doctor|treatment|dosage|"
        r"blood pressure|fever)\b",
        re.IGNORECASE,
    ),
    "legal": re.compile(
        r"\b(contract|lawsuit|court|legal advice|attorney|liability|"
        r"terms and conditions)\b",
        re.IGNORECASE,
    ),
}

_CODE_SIGNALS = re.compile(
    r"```|\b(function|class|bug|debug|compile|stack trace|python|javascript|"
    r"typescript|java|golang|rust|sql|api endpoint|regex)\b",
    re.IGNORECASE,
)
_MATH_SIGNALS = re.compile(
    r"\b(equation|calculate|integral|derivative|probability|algebra|"
    r"geometry|theorem|solve for|percentage of)\b|\d+\s*[-+*/^=]\s*\d+",
    re.IGNORECASE,
)
_REASONING_SIGNALS = re.compile(
    r"\b(prove|step by step|analyze|analyse|compare|trade-?offs?|design|"
    r"architect\w*|why does|explain why|evaluate|strategy|root cause)\b",
    re.IGNORECASE,
)
_JSON_SIGNALS = re.compile(
    r"\b(json|json schema|structured output|return only|respond with an? "
    r"(object|array|list))\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RequestFeatures:
    token_estimate: int
    task_type: TaskType
    risk_flags: tuple[str, ...] = ()
    reasoning_signals: int = 0
    requires_json: bool = False


@dataclass(frozen=True)
class RouteDecision:
    tier: str
    model: str
    reason: str
    features: RequestFeatures = field(default_factory=lambda: RequestFeatures(0, "qa"))


def _estimate_tokens(text: str) -> int:
    return max(1, len(text.split()))


def extract_features(
    messages: list[ProviderMessage], task_hint: str | None = None
) -> RequestFeatures:
    text = "\n".join(message.content for message in messages)
    risk_flags = tuple(
        flag for flag, pattern in _RISK_PATTERNS.items() if pattern.search(text)
    )
    requires_json = bool(_JSON_SIGNALS.search(text))
    reasoning_signals = len(_REASONING_SIGNALS.findall(text))

    if task_hint and task_hint.lower() in KNOWN_TASK_HINTS:
        task_type = task_hint.lower()
    elif reasoning_signals >= 2:
        task_type = "reasoning"
    elif _CODE_SIGNALS.search(text):
        task_type = "code"
    elif _MATH_SIGNALS.search(text):
        task_type = "math"
    elif reasoning_signals:
        task_type = "reasoning"
    elif requires_json:
        task_type = "json"
    else:
        task_type = "qa"

    return RequestFeatures(
        token_estimate=_estimate_tokens(text),
        task_type=task_type,
        risk_flags=risk_flags,
        reasoning_signals=reasoning_signals,
        requires_json=requires_json,
    )


class RulesRouter:
    """Deterministic tier selection from policy + request features."""

    def __init__(self, policy: Policy) -> None:
        self._policy = policy

    def decide(
        self, messages: list[ProviderMessage], task_hint: str | None = None
    ) -> RouteDecision:
        features = extract_features(messages, task_hint=task_hint)
        tier, reason = self._apply_rules(features)
        return RouteDecision(
            tier=tier,
            model=self._policy.tier(tier).model,
            reason=reason,
            features=features,
        )

    @staticmethod
    def _apply_rules(features: RequestFeatures) -> tuple[str, str]:
        # 1. Risk first: a wrong cheap answer costs more than the tokens saved.
        if features.risk_flags:
            return "frontier", f"risk flags: {','.join(features.risk_flags)}"
        # 2. Hard reasoning: explicit reasoning task with depth or length.
        if features.task_type == "reasoning" and (
            features.reasoning_signals >= 2 or features.token_estimate > 400
        ):
            return "frontier", "hard reasoning task"
        if features.token_estimate > 1500:
            return "frontier", f"long context ({features.token_estimate} tokens)"
        # 3. Structured or technical work needs the mid tier's reliability.
        if features.task_type in {"code", "math", "json", "reasoning"}:
            return "mid", f"{features.task_type} task"
        if features.requires_json:
            return "mid", "structured JSON output required"
        if features.token_estimate > 150:
            return "mid", f"medium length ({features.token_estimate} tokens)"
        # 4. Simple QA: cheap tier, verified later by the cascade (#8/#9).
        return "cheap", "simple QA, low risk"
