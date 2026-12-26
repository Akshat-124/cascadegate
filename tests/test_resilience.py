"""Resilience tests (#14): breaker transitions, retries, chaos, limits."""

import asyncio
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.cascade import Cascade
from app.providers import (
    CompletionRequest,
    MockBehavior,
    MockProvider,
    ProviderMessage,
    ProviderRefusalError,
    ProviderServerError,
    TokenUsage,
)
from app.resilience import CircuitBreaker, RateLimiter, ResilientProvider

client = TestClient(main.app)
REQUEST = CompletionRequest(
    model="mock-cheap",
    messages=[ProviderMessage(role="user", content="What is the capital of Japan?")],
)


def no_sleep():
    async def sleep(_seconds):
        return None

    return sleep


def resilient(script, breaker=None, **kwargs):
    inner = MockProvider(name="mock-cheap", model="mock-cheap", script=script)
    breaker = breaker or CircuitBreaker(name="mock-cheap", failure_threshold=3)
    provider = ResilientProvider(
        inner, breaker, sleep=no_sleep(), base_delay_seconds=0.001, **kwargs
    )
    return provider, inner, breaker


def test_breaker_opens_after_threshold_and_rejects_fast() -> None:
    now = [0.0]
    breaker = CircuitBreaker(
        name="p", failure_threshold=3, reset_timeout_seconds=30,
        clock=lambda: now[0],
    )
    for _ in range(3):
        assert breaker.allow()
        breaker.record_failure()
    assert breaker.state == "open"
    assert breaker.allow() is False
    assert breaker.snapshot()["rejected"] == 1


def test_breaker_half_open_probe_success_closes() -> None:
    now = [0.0]
    breaker = CircuitBreaker(
        name="p", failure_threshold=1, reset_timeout_seconds=30,
        clock=lambda: now[0],
    )
    breaker.record_failure()
    assert breaker.state == "open"
    now[0] += 31
    assert breaker.allow() is True
    assert breaker.state == "half_open"
    assert breaker.allow() is False  # one probe at a time
    breaker.record_success()
    assert breaker.state == "closed"
    assert breaker.snapshot()["transitions"] >= 3


def test_breaker_half_open_probe_failure_reopens() -> None:
    now = [0.0]
    breaker = CircuitBreaker(
        name="p", failure_threshold=1, reset_timeout_seconds=30,
        clock=lambda: now[0],
    )
    breaker.record_failure()
    now[0] += 31
    assert breaker.allow() is True
    breaker.record_failure()
    assert breaker.state == "open"
    assert breaker.allow() is False


def test_transient_failure_retried_with_success() -> None:
    provider, inner, breaker = resilient(
        [MockBehavior(kind="server_error"), MockBehavior(text="Tokyo.")]
    )
    result = asyncio.run(provider.complete(REQUEST))
    assert result.text == "Tokyo."
    assert provider.retries == 1
    assert len(inner.calls) == 2
    assert breaker.state == "closed"


def test_refusal_is_never_retried() -> None:
    provider, inner, _ = resilient([MockBehavior(kind="refusal")])
    with pytest.raises(ProviderRefusalError):
        asyncio.run(provider.complete(REQUEST))
    assert provider.retries == 0
    assert len(inner.calls) == 1


def test_retries_exhausted_records_breaker_failure() -> None:
    provider, inner, breaker = resilient(
        [MockBehavior(kind="timeout")] * 3, max_retries=2
    )
    with pytest.raises(Exception, match="timed out"):
        asyncio.run(provider.complete(REQUEST))
    assert len(inner.calls) == 3
    assert breaker.snapshot()["failures"] == 1


def test_open_breaker_fails_fast_without_calling_provider() -> None:
    breaker = CircuitBreaker(name="mock-cheap", failure_threshold=1)
    breaker.record_failure()
    provider, inner, _ = resilient([MockBehavior(text="Tokyo.")], breaker=breaker)
    with pytest.raises(ProviderServerError, match="circuit open"):
        asyncio.run(provider.complete(REQUEST))
    assert inner.calls == []


def test_rate_limiter_sliding_window() -> None:
    now = [0.0]
    limiter = RateLimiter(clock=lambda: now[0])
    assert limiter.allow("t", 2)[0]
    assert limiter.allow("t", 2)[0]
    allowed, retry_after = limiter.allow("t", 2)
    assert not allowed and retry_after > 0
    assert limiter.allow("other", 2)[0]  # per-tenant
    now[0] += 61
    assert limiter.allow("t", 2)[0]


@pytest.fixture
def chaos_gateway(monkeypatch):
    """Gateway whose cheap provider is dead; mid/frontier healthy."""
    breakers = {}
    providers = {}
    scripts = {
        "cheap": [MockBehavior(kind="server_error")] * 50,
        "mid": [],
        "frontier": [],
    }
    for tier in main.policy.tiers:
        inner = MockProvider(
            name=f"mock-{tier}", model=f"mock-{tier}", script=scripts[tier]
        )
        breakers[tier] = CircuitBreaker(
            name=inner.name, failure_threshold=2, reset_timeout_seconds=60
        )
        providers[tier] = ResilientProvider(
            inner, breakers[tier], max_retries=1,
            sleep=no_sleep(), base_delay_seconds=0.001,
        )
    monkeypatch.setattr(main, "breakers", breakers)
    monkeypatch.setattr(main, "providers", providers)
    monkeypatch.setattr(
        main, "cascade",
        Cascade(providers=providers, policy=main.policy, ledger=main.ledger),
    )
    return breakers


def chat(prompt: str, tenant: str):
    return client.post(
        "/v1/chat/completions",
        json={"model": "cascadegate/auto",
              "messages": [{"role": "user", "content": prompt}]},
        headers={"X-Tenant-Id": tenant},
    )


def test_chaos_killing_cheap_provider_shifts_traffic_no_user_errors(
    chaos_gateway,
) -> None:
    prompts = [
        "What is the capital of Japan?",
        "What is the capital of France?",
        "What is the capital of Italy?",
        "What is the capital of Spain?",
        "What is the capital of Norway?",
    ]
    for prompt in prompts:
        response = chat(prompt, tenant="chaos-tenant")
        assert response.status_code == 200, response.text
        assert response.headers["X-Final-Tier"] == "mid"
    # Breaker opened and now rejects fast; traffic still succeeds.
    assert chaos_gateway["cheap"].state == "open"
    metrics = client.get("/v1/resilience/metrics").json()
    assert metrics["circuit_breakers"]["cheap"]["state"] == "open"
    assert metrics["circuit_breakers"]["cheap"]["rejected"] >= 1


def test_budget_exceeded_tenant_gets_clear_429() -> None:
    tenant = "budget-tenant"
    # Record spend beyond the default tenant budget ($50 example policy).
    main.ledger.record(
        tenant=tenant, tier="frontier", model="mock-frontier",
        usage=TokenUsage(0, 0), attempt_costs=[Decimal("60")],
    )
    response = chat("What is the capital of Japan?", tenant=tenant)
    assert response.status_code == 429
    assert "budget" in response.json()["error"]["message"].lower()
    # A different tenant is unaffected.
    ok = chat("What is the capital of France?", tenant="budget-other")
    assert ok.status_code == 200


def test_rate_limited_tenant_gets_429_with_retry_after(monkeypatch) -> None:
    limiter = RateLimiter()
    monkeypatch.setattr(main, "rate_limiter", limiter)
    tenant = "rate-tenant"
    limit = main.policy.tenant(tenant).requests_per_minute
    for _ in range(limit):
        assert limiter.allow(tenant, limit)[0]
    response = chat("What is the capital of Japan?", tenant=tenant)
    assert response.status_code == 429
    assert "rate limit" in response.json()["error"]["message"].lower()
    assert int(response.headers["Retry-After"]) >= 1


def test_resilience_metrics_endpoint_shape() -> None:
    body = client.get("/v1/resilience/metrics").json()
    assert set(body["circuit_breakers"]) == {"cheap", "mid", "frontier"}
    for snapshot in body["circuit_breakers"].values():
        assert snapshot["state"] in {"closed", "open", "half_open"}
    assert "rate_limiter" in body
