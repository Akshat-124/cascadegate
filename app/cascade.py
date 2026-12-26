"""Cheap-first cascade with automatic escalation.

The core differentiator: try the routed tier, verify the answer with
deterministic rules (#8), and escalate to the next tier only when
verification fails (or the provider errors). Attempts are capped, every
attempt is traced (tier, model, verdict, latency, cost), costs are
summed across attempts, and the escalation rate is tracked as a metric.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from decimal import Decimal

from app.accounting import UsageLedger
from app.observability import get_tracer
from app.policy import Policy
from app.providers import (
    CompletionRequest,
    CompletionResult,
    Provider,
    ProviderError,
    ProviderMessage,
    TokenUsage,
)
from app.router import RouteDecision
from app.verifier import VerificationResult, verify_answer

MAX_ATTEMPTS = 3


@dataclass(frozen=True)
class Attempt:
    tier: str
    model: str
    verdict: str  # "pass" | "fail" | "error"
    failures: tuple[str, ...]
    latency_ms: float
    cost_usd: Decimal

    def trace(self) -> str:
        detail = f"({','.join(self.failures)})" if self.failures else ""
        return f"{self.tier}:{self.verdict}{detail}"


@dataclass(frozen=True)
class CascadeResult:
    result: CompletionResult
    final_tier: str
    attempts: tuple[Attempt, ...]
    verification: VerificationResult
    total_cost_usd: Decimal
    total_usage: TokenUsage

    @property
    def escalated(self) -> bool:
        return len(self.attempts) > 1

    @property
    def trace(self) -> str:
        return ">".join(attempt.trace() for attempt in self.attempts)


@dataclass
class CascadeMetrics:
    requests: int = 0
    escalations: int = 0
    attempts: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def record(self, result: CascadeResult) -> None:
        with self._lock:
            self.requests += 1
            self.attempts += len(result.attempts)
            if result.escalated:
                self.escalations += 1

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "requests": self.requests,
                "escalations": self.escalations,
                "attempts": self.attempts,
                "escalation_rate": (
                    self.escalations / self.requests if self.requests else 0.0
                ),
            }


class Cascade:
    def __init__(
        self,
        *,
        providers: dict[str, Provider],
        policy: Policy,
        ledger: UsageLedger,
        max_attempts: int = MAX_ATTEMPTS,
    ) -> None:
        self._providers = providers
        self._policy = policy
        self._ledger = ledger
        self._max_attempts = max(1, max_attempts)
        self.metrics = CascadeMetrics()

    def _tier_path(self, start_tier: str) -> list[str]:
        order = self._policy.routing.escalation_order
        path = (
            order[order.index(start_tier) :]
            if start_tier in order
            else [start_tier]
        )
        return path[: self._max_attempts]

    async def run(
        self,
        *,
        decision: RouteDecision,
        messages: list[ProviderMessage],
        temperature: float | None = None,
        max_tokens: int | None = None,
        request_id: str | None = None,
    ) -> CascadeResult:
        attempts: list[Attempt] = []
        total_usage = TokenUsage(0, 0)
        last_error: ProviderError | None = None

        tracer = get_tracer()
        for tier in self._tier_path(decision.tier):
            model = self._policy.tier(tier).model
            started = time.perf_counter()
            # Current-span context so provider/verify spans nest under
            # the attempt; exited explicitly on continue/return paths.
            span_ctx = tracer.start_as_current_span(f"cascade.attempt.{tier}")
            attempt_span = span_ctx.__enter__()
            attempt_span.set_attribute("cascadegate.tier", tier)
            attempt_span.set_attribute("cascadegate.model", model)
            try:
                with tracer.start_as_current_span("provider.complete"):
                    result = await self._providers[tier].complete(
                        CompletionRequest(
                            model=model,
                            messages=messages,
                            temperature=temperature,
                            max_tokens=max_tokens,
                            request_id=request_id,
                        )
                    )
            except ProviderError as exc:
                # A provider failure escalates like a verification failure,
                # unless this was the last tier — then it propagates.
                attempts.append(
                    Attempt(
                        tier=tier,
                        model=model,
                        verdict="error",
                        failures=(type(exc).__name__,),
                        latency_ms=(time.perf_counter() - started) * 1000,
                        cost_usd=Decimal(0),
                    )
                )
                attempt_span.set_attribute("cascadegate.verdict", "error")
                attempt_span.set_attribute(
                    "cascadegate.failure", type(exc).__name__
                )
                span_ctx.__exit__(None, None, None)
                last_error = exc
                continue

            with tracer.start_as_current_span("verify") as verify_span:
                verification = verify_answer(
                    result.text, requires_json=decision.features.requires_json
                )
                verify_span.set_attribute(
                    "cascadegate.verification",
                    "pass" if verification.passed else "fail",
                )
                if verification.failures:
                    verify_span.set_attribute(
                        "cascadegate.failure_codes",
                        ",".join(verification.failures),
                    )
            cost = self._ledger.price(tier, result.usage)
            attempts.append(
                Attempt(
                    tier=tier,
                    model=result.model,
                    verdict="pass" if verification.passed else "fail",
                    failures=verification.failures,
                    latency_ms=result.latency_ms,
                    cost_usd=cost,
                )
            )
            attempt_span.set_attribute(
                "cascadegate.verdict", "pass" if verification.passed else "fail"
            )
            attempt_span.set_attribute("cascadegate.cost_usd", float(cost))
            span_ctx.__exit__(None, None, None)
            total_usage = TokenUsage(
                total_usage.prompt_tokens + result.usage.prompt_tokens,
                total_usage.completion_tokens + result.usage.completion_tokens,
            )
            is_last = tier == self._tier_path(decision.tier)[-1]
            if verification.passed or is_last:
                outcome = CascadeResult(
                    result=result,
                    final_tier=tier,
                    attempts=tuple(attempts),
                    verification=verification,
                    total_cost_usd=sum(
                        (a.cost_usd for a in attempts), Decimal(0)
                    ),
                    total_usage=total_usage,
                )
                self.metrics.record(outcome)
                return outcome

        # Every tier errored: surface the last provider failure.
        assert last_error is not None
        raise last_error
