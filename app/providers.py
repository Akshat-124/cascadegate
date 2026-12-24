"""Provider adapter interface and the deterministic mock provider.

Every model backend (OpenAI-compatible HTTP in #5, local runtimes, ...)
implements the `Provider` protocol, so the router, cascade, verifier,
and eval harness never depend on a vendor SDK.

`MockProvider` is how tests and CI stay deterministic and free: scripted
responses, simulated token usage, and failure modes (timeout, 5xx,
malformed JSON answer, refusal) on demand. CI must never call paid APIs.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Literal, Protocol, runtime_checkable


@dataclass(frozen=True)
class ProviderMessage:
    role: str
    content: str


@dataclass(frozen=True)
class CompletionRequest:
    model: str
    messages: list[ProviderMessage]
    temperature: float | None = None
    max_tokens: int | None = None
    request_id: str | None = None


@dataclass(frozen=True)
class TokenUsage:
    prompt_tokens: int
    completion_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass(frozen=True)
class CompletionResult:
    text: str
    model: str
    provider: str
    usage: TokenUsage
    latency_ms: float
    finish_reason: str = "stop"


class ProviderError(RuntimeError):
    """Base class for provider failures the gateway must handle."""


class ProviderTimeoutError(ProviderError):
    """The provider did not answer within its timeout."""


class ProviderServerError(ProviderError):
    """The provider returned a 5xx (or otherwise retryable) failure."""

    def __init__(self, message: str, status_code: int = 500) -> None:
        super().__init__(message)
        self.status_code = status_code


class ProviderRefusalError(ProviderError):
    """The provider refused to answer (content policy or similar)."""


class ProviderClientError(ProviderError):
    """The provider rejected the request with a non-retryable 4xx."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


@runtime_checkable
class Provider(Protocol):
    """The contract every model backend implements."""

    name: str

    async def complete(self, request: CompletionRequest) -> CompletionResult:
        """Return a completion, or raise a `ProviderError` subclass."""
        ...


MockBehaviorKind = Literal["success", "timeout", "server_error", "malformed_json", "refusal"]


@dataclass(frozen=True)
class MockBehavior:
    """One scripted mock response.

    `latency_ms` is the latency reported in the result; `delay_seconds`
    is real time actually slept (kept 0 by default so tests stay fast).
    """

    kind: MockBehaviorKind = "success"
    text: str | None = None
    latency_ms: float = 5.0
    delay_seconds: float = 0.0
    status_code: int = 500


def _count_tokens(text: str) -> int:
    return max(1, len(text.split()))


@dataclass
class MockProvider:
    """Deterministic provider for tests, CI, and local development.

    Responses come from the script queue first; once it is empty the mock
    answers deterministically from the last user message. Every call is
    recorded in `calls` for assertions.
    """

    name: str = "mock"
    model: str = "mock-model"
    script: list[MockBehavior] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._queue: deque[MockBehavior] = deque(self.script)
        self.calls: list[CompletionRequest] = []

    async def complete(self, request: CompletionRequest) -> CompletionResult:
        self.calls.append(request)
        behavior = self._queue.popleft() if self._queue else MockBehavior()
        started = time.perf_counter()
        if behavior.delay_seconds > 0:
            await asyncio.sleep(behavior.delay_seconds)

        if behavior.kind == "timeout":
            raise ProviderTimeoutError(f"{self.name} timed out (simulated)")
        if behavior.kind == "server_error":
            raise ProviderServerError(
                f"{self.name} returned {behavior.status_code} (simulated)",
                status_code=behavior.status_code,
            )
        if behavior.kind == "refusal":
            raise ProviderRefusalError(f"{self.name} refused the request (simulated)")

        if behavior.text is not None:
            text = behavior.text
        elif behavior.kind == "malformed_json":
            # Looks like JSON, is not: exercises the verifier in #8.
            text = '{"answer": "broken", '
        else:
            last_user = next(
                (m.content for m in reversed(request.messages) if m.role == "user"),
                "",
            )
            text = f"Mock response to: {last_user}" if last_user else "Mock response."

        prompt_tokens = sum(_count_tokens(m.content) for m in request.messages)
        elapsed_ms = (time.perf_counter() - started) * 1000
        return CompletionResult(
            text=text,
            model=self.model,
            provider=self.name,
            usage=TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=_count_tokens(text),
            ),
            latency_ms=max(behavior.latency_ms, elapsed_ms),
        )
