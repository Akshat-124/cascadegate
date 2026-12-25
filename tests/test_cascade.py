import asyncio
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from app.accounting import UsageLedger
from app.cascade import Cascade
from app.main import app
from app.policy import load_policy
from app.providers import MockBehavior, MockProvider, ProviderMessage
from app.router import RouteDecision, RulesRouter

client = TestClient(app)
policy = load_policy(None)
router = RulesRouter(policy)


def make_cascade(scripts: dict[str, list[MockBehavior]]) -> Cascade:
    providers = {
        tier: MockProvider(
            name=f"mock-{tier}", model=f"mock-{tier}", script=scripts.get(tier, [])
        )
        for tier in policy.tiers
    }
    return Cascade(providers=providers, policy=policy, ledger=UsageLedger(policy))


def run(cascade: Cascade, prompt: str):
    messages = [ProviderMessage(role="user", content=prompt)]
    # Start at cheap to exercise the full cascade; features (e.g.
    # requires_json) still come from the real router.
    decision = RouteDecision(
        tier="cheap",
        model="mock-cheap",
        reason="test",
        features=router.decide(messages).features,
    )
    return asyncio.run(cascade.run(decision=decision, messages=messages))


def test_cheap_pass_does_not_escalate() -> None:
    cascade = make_cascade({"cheap": [MockBehavior(text="Paris.")]})
    outcome = run(cascade, "What is the capital of France?")
    assert outcome.final_tier == "cheap"
    assert not outcome.escalated
    assert outcome.trace == "cheap:pass"


def test_verification_failure_escalates_and_returns_stronger_answer() -> None:
    cascade = make_cascade(
        {
            "cheap": [MockBehavior(kind="malformed_json")],
            "mid": [MockBehavior(text='{"colors": ["red", "blue", "green"]}')],
        }
    )
    outcome = run(cascade, "List three colors, return only JSON")
    assert outcome.escalated
    assert outcome.final_tier == "mid"
    assert outcome.result.text.startswith('{"colors"')
    assert outcome.verification.passed
    assert outcome.trace == "cheap:fail(invalid_json)>mid:pass"


def test_trace_shows_model_verdict_latency_cost_per_attempt() -> None:
    cascade = make_cascade(
        {
            "cheap": [MockBehavior(kind="malformed_json")],
            "mid": [MockBehavior(text='{"ok": true}')],
        }
    )
    outcome = run(cascade, "Return only JSON with ok true")
    assert len(outcome.attempts) == 2
    for attempt in outcome.attempts:
        assert attempt.model.startswith("mock-")
        assert attempt.verdict in {"pass", "fail"}
        assert attempt.latency_ms >= 0
        assert attempt.cost_usd >= Decimal(0)
    assert outcome.total_cost_usd == sum(
        (a.cost_usd for a in outcome.attempts), Decimal(0)
    )


def test_attempt_cap_enforced_no_infinite_escalation() -> None:
    cascade = make_cascade(
        {
            "cheap": [MockBehavior(kind="malformed_json")],
            "mid": [MockBehavior(kind="malformed_json")],
            "frontier": [MockBehavior(kind="malformed_json")],
        }
    )
    outcome = run(cascade, "Return only JSON")
    assert len(outcome.attempts) == 3
    assert outcome.final_tier == "frontier"
    assert not outcome.verification.passed


def test_provider_error_escalates_to_next_tier() -> None:
    cascade = make_cascade(
        {
            "cheap": [MockBehavior(kind="timeout")],
            "mid": [MockBehavior(text="Recovered answer.")],
        }
    )
    outcome = run(cascade, "What is the capital of France?")
    assert outcome.final_tier == "mid"
    assert outcome.attempts[0].verdict == "error"
    assert outcome.result.text == "Recovered answer."


def test_all_tiers_erroring_raises_last_error() -> None:
    cascade = make_cascade(
        {
            "cheap": [MockBehavior(kind="timeout")],
            "mid": [MockBehavior(kind="server_error")],
            "frontier": [MockBehavior(kind="timeout")],
        }
    )
    with pytest.raises(Exception, match="timed out"):
        run(cascade, "What is the capital of France?")


def test_escalation_rate_metric() -> None:
    cascade = make_cascade(
        {
            "cheap": [
                MockBehavior(text="Paris."),
                MockBehavior(kind="malformed_json"),
            ],
            "mid": [MockBehavior(text='{"ok": true}')],
        }
    )
    run(cascade, "What is the capital of France?")
    run(cascade, "Return only JSON")
    metrics = cascade.metrics.snapshot()
    assert metrics["requests"] == 2
    assert metrics["escalations"] == 1
    assert metrics["escalation_rate"] == 0.5


def test_gateway_escalates_json_request_through_tiers() -> None:
    # Mock answers in prose on every tier, so a JSON-required request
    # (routed to mid) escalates mid -> frontier and returns the frontier
    # answer with the full trace. (Real providers would pass earlier.)
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "cascadegate/auto",
            "messages": [
                {"role": "user", "content": "List three colors, return only JSON"}
            ],
        },
    )
    assert response.status_code == 200
    assert response.headers["X-Escalated"] == "true"
    assert response.headers["X-Attempts"] == "2"
    assert response.headers["X-Final-Tier"] == "frontier"
    assert "mid:fail(invalid_json)" in response.headers["X-Attempt-Trace"]
    assert response.json()["model"] == "mock-frontier"


def test_gateway_simple_request_stays_cheap() -> None:
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "cascadegate/auto",
            "messages": [{"role": "user", "content": "What is the capital of Japan?"}],
        },
    )
    assert response.headers["X-Escalated"] == "false"
    assert response.headers["X-Attempts"] == "1"
    assert response.headers["X-Attempt-Trace"] == "cheap:pass"


def test_cascade_metrics_endpoint() -> None:
    response = client.get("/v1/cascade/metrics")
    assert response.status_code == 200
    body = response.json()
    assert body["requests"] >= 1
    assert 0.0 <= body["escalation_rate"] <= 1.0
