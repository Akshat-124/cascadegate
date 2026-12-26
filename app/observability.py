"""Prometheus metrics and OpenTelemetry tracing (#16).

Privacy/cardinality rules, enforced by construction:
- No prompt or response text in metric labels, span attributes, or logs.
- No tenant label on any metric (unbounded cardinality + tenant leakage).
- Label values come only from small fixed sets: tier, verdict, cache
  result, verification code, HTTP status class.

Tracing: one root span per chat request with child spans for routing,
cache lookup, and each cascade attempt (provider + verify). Export is
opt-in via ``OTEL_TRACES_EXPORTER=console``; by default spans are
created but not exported anywhere, so local runs stay quiet. Point an
OTLP collector at the standard ``OTEL_EXPORTER_OTLP_*`` variables with
the OTLP exporter package installed to ship traces in production.
"""

from __future__ import annotations

import os
from decimal import Decimal

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
    SpanExporter,
)
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

__all__ = [
    "CONTENT_TYPE_LATEST",
    "Metrics",
    "get_tracer",
    "metrics",
    "setup_tracing",
]

_TRACER_NAME = "cascadegate"


def setup_tracing(
    service_name: str = "cascadegate",
    exporter: SpanExporter | None = None,
) -> TracerProvider:
    """Install a tracer provider; export only when asked.

    Tests pass an ``InMemorySpanExporter``. Production sets
    ``OTEL_TRACES_EXPORTER=console`` for stdout export, or installs an
    OTLP exporter package and wires it here.
    """
    provider = TracerProvider(
        resource=Resource.create({"service.name": service_name})
    )
    if exporter is not None:
        provider.add_span_processor(SimpleSpanProcessor(exporter))
    elif os.environ.get("OTEL_TRACES_EXPORTER", "").lower() == "console":
        provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
    trace.set_tracer_provider(provider)
    return provider


def get_tracer() -> trace.Tracer:
    return trace.get_tracer(_TRACER_NAME)


class Metrics:
    """Prometheus metrics on a private registry (test-friendly)."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "cascadegate_requests_total",
            "Chat completion requests by outcome.",
            ["route_tier", "final_tier", "cache", "verification", "status"],
            registry=self.registry,
        )
        self.latency = Histogram(
            "cascadegate_request_latency_seconds",
            "End-to-end chat completion latency.",
            ["final_tier", "cache"],
            buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30),
            registry=self.registry,
        )
        self.cost = Counter(
            "cascadegate_cost_usd_total",
            "Estimated provider cost in USD (dated example pricing).",
            ["final_tier"],
            registry=self.registry,
        )
        self.tokens = Counter(
            "cascadegate_tokens_total",
            "Tokens consumed across all attempts.",
            ["kind"],
            registry=self.registry,
        )
        self.attempts = Counter(
            "cascadegate_provider_attempts_total",
            "Cascade attempts by tier and verdict.",
            ["tier", "verdict"],
            registry=self.registry,
        )
        self.escalations = Counter(
            "cascadegate_escalations_total",
            "Requests that escalated beyond the routed tier.",
            registry=self.registry,
        )
        self.cache_lookups = Counter(
            "cascadegate_cache_lookups_total",
            "Semantic cache lookups by result.",
            ["result"],
            registry=self.registry,
        )
        self.verification_failures = Counter(
            "cascadegate_verification_failures_total",
            "Deterministic verification failures by code.",
            ["code"],
            registry=self.registry,
        )
        self.breaker_state = Gauge(
            "cascadegate_circuit_breaker_state",
            "Circuit breaker state per tier: 0=closed, 1=half-open, 2=open.",
            ["tier"],
            registry=self.registry,
        )
        self.rate_limit_rejections = Counter(
            "cascadegate_rate_limit_rejections_total",
            "Requests rejected by rate or budget limits.",
            ["reason"],
            registry=self.registry,
        )

    def record_chat(
        self,
        *,
        route_tier: str,
        final_tier: str,
        cache: str,
        verification: str,
        status: int,
        latency_seconds: float,
        cost_usd: Decimal,
        prompt_tokens: int,
        completion_tokens: int,
        escalated: bool,
        attempts: list[tuple[str, str]],
        failure_codes: list[str],
    ) -> None:
        self.requests.labels(
            route_tier=route_tier,
            final_tier=final_tier,
            cache=cache,
            verification=verification,
            status=str(status),
        ).inc()
        self.latency.labels(final_tier=final_tier, cache=cache).observe(
            max(latency_seconds, 0.0)
        )
        if cost_usd:
            self.cost.labels(final_tier=final_tier).inc(float(cost_usd))
        if prompt_tokens:
            self.tokens.labels(kind="prompt").inc(prompt_tokens)
        if completion_tokens:
            self.tokens.labels(kind="completion").inc(completion_tokens)
        for tier, verdict in attempts:
            self.attempts.labels(tier=tier, verdict=verdict).inc()
        if escalated:
            self.escalations.inc()
        self.cache_lookups.labels(result=cache).inc()
        for code in failure_codes:
            self.verification_failures.labels(code=code).inc()

    def record_rejection(self, reason: str) -> None:
        """Rate/budget rejection; reason is 'rate_limit' or 'budget'."""
        self.rate_limit_rejections.labels(reason=reason).inc()
        self.requests.labels(
            route_tier="none",
            final_tier="none",
            cache="bypass",
            verification="none",
            status="429",
        ).inc()

    def set_breaker_states(self, states: dict[str, str]) -> None:
        values = {"closed": 0, "half_open": 1, "open": 2}
        for tier, state in states.items():
            self.breaker_state.labels(tier=tier).set(values.get(state, 0))

    def render(self) -> bytes:
        return generate_latest(self.registry)


metrics = Metrics()
