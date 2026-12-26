"""Resilience: circuit breakers, safe retries, rate/budget limits (#14).

Providers go down; the gateway's job is to make that boring:

- A per-provider **circuit breaker** (closed → open → half-open) stops
  hammering a failing provider; while open, requests fail fast and
  the cascade escalates to the next tier instead.
- **Retries with jitter** only where safe: timeouts and 5xx are
  transient, refusals and 4xx are not retried.
- **Per-tenant rate and budget limits** return clean 429s. A tenant
  over budget gets a clear error, never a silent downgrade.

Breaker state and counters are exposed as metrics so an operator can
see a provider melting before users do.
"""

from __future__ import annotations

import asyncio
import random
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field

from app.providers import (
    CompletionRequest,
    CompletionResult,
    Provider,
    ProviderError,
    ProviderServerError,
    ProviderTimeoutError,
)

# Only transient failures are safe to retry.
RETRYABLE = (ProviderTimeoutError, ProviderServerError)


@dataclass
class CircuitBreaker:
    name: str
    failure_threshold: int = 3
    reset_timeout_seconds: float = 30.0
    clock: object = time.monotonic
    _state: str = "closed"
    _consecutive_failures: int = 0
    _opened_at: float = 0.0
    _probe_in_flight: bool = False
    successes: int = 0
    failures: int = 0
    rejected: int = 0
    transitions: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    def _transition(self, new_state: str) -> None:
        if self._state != new_state:
            self._state = new_state
            self.transitions += 1

    def allow(self) -> bool:
        """True when a request may proceed to the provider."""
        with self._lock:
            if self._state == "closed":
                return True
            if self._state == "open":
                if self.clock() - self._opened_at >= self.reset_timeout_seconds:
                    self._transition("half_open")
                    self._probe_in_flight = True
                    return True
                self.rejected += 1
                return False
            # half_open: one probe at a time
            if self._probe_in_flight:
                self.rejected += 1
                return False
            self._probe_in_flight = True
            return True

    def record_success(self) -> None:
        with self._lock:
            self.successes += 1
            self._consecutive_failures = 0
            self._probe_in_flight = False
            self._transition("closed")

    def record_failure(self) -> None:
        with self._lock:
            self.failures += 1
            self._consecutive_failures += 1
            self._probe_in_flight = False
            if (
                self._state == "half_open"
                or self._consecutive_failures >= self.failure_threshold
            ):
                self._opened_at = self.clock()
                self._transition("open")

    def reset(self) -> None:
        with self._lock:
            self._state = "closed"
            self._consecutive_failures = 0
            self._probe_in_flight = False
            self.successes = self.failures = self.rejected = self.transitions = 0

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "name": self.name,
                "state": self._state,
                "consecutive_failures": self._consecutive_failures,
                "successes": self.successes,
                "failures": self.failures,
                "rejected": self.rejected,
                "transitions": self.transitions,
            }


class ResilientProvider:
    """Provider wrapper: circuit breaker + jittered retries where safe."""

    def __init__(
        self,
        inner: Provider,
        breaker: CircuitBreaker,
        *,
        max_retries: int = 2,
        base_delay_seconds: float = 0.05,
        sleep=asyncio.sleep,
        rng: random.Random | None = None,
    ) -> None:
        self._inner = inner
        self.breaker = breaker
        self.name = inner.name
        self._max_retries = max(0, max_retries)
        self._base_delay = base_delay_seconds
        self._sleep = sleep
        self._rng = rng or random.Random()
        self.retries = 0

    async def complete(self, request: CompletionRequest) -> CompletionResult:
        if not self.breaker.allow():
            # Fail fast so the cascade escalates instead of waiting.
            raise ProviderServerError(
                f"circuit open for provider {self.name}", status_code=503
            )
        attempt = 0
        while True:
            try:
                result = await self._inner.complete(request)
            except RETRYABLE:
                if attempt >= self._max_retries:
                    self.breaker.record_failure()
                    raise
                attempt += 1
                self.retries += 1
                delay = self._base_delay * (2 ** (attempt - 1))
                await self._sleep(delay + self._rng.uniform(0, delay))
                continue
            except ProviderError:
                # Refusals/4xx: not transient, never retried, and they do
                # not count against the breaker (the provider is up).
                self.breaker.record_success()
                raise
            self.breaker.record_success()
            return result


class RateLimiter:
    """Per-tenant sliding-window rate limiter (requests per minute)."""

    def __init__(self, clock=time.monotonic) -> None:
        self._clock = clock
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()
        self.rejected = 0

    def allow(self, tenant: str, limit_per_minute: int) -> tuple[bool, float]:
        """Returns (allowed, retry_after_seconds)."""
        now = self._clock()
        with self._lock:
            window = self._hits[tenant]
            while window and now - window[0] >= 60.0:
                window.popleft()
            if len(window) >= limit_per_minute:
                self.rejected += 1
                return False, max(0.0, 60.0 - (now - window[0]))
            window.append(now)
            return True, 0.0

    def snapshot(self) -> dict:
        with self._lock:
            return {"rejected": self.rejected, "tenants_tracked": len(self._hits)}
