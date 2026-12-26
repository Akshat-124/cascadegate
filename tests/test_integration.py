"""End-to-end integration suite through the HTTP API (#10).

Every scenario runs against scripted mock providers: zero external
calls, zero API money, deterministic in CI. The cache-hit scenario
lands with the semantic cache itself (#13).
"""

import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.cascade import Cascade
from app.providers import MockBehavior, MockProvider

client = TestClient(main.app)


@pytest.fixture
def scripted(monkeypatch):
    """Swap the gateway cascade for one with scripted mock providers."""

    def install(scripts: dict[str, list[MockBehavior]]) -> dict[str, MockProvider]:
        providers = {
            tier: MockProvider(
                name=f"mock-{tier}",
                model=f"mock-{tier}",
                script=scripts.get(tier, []),
            )
            for tier in main.policy.tiers
        }
        cascade = Cascade(
            providers=providers, policy=main.policy, ledger=main.ledger
        )
        monkeypatch.setattr(main, "cascade", cascade)
        return providers

    return install


def chat(prompt: str, **headers: str):
    return client.post(
        "/v1/chat/completions",
        json={
            "model": "cascadegate/auto",
            "messages": [{"role": "user", "content": prompt}],
        },
        headers=headers,
    )


def test_happy_path_simple_qa_stays_cheap(scripted) -> None:
    providers = scripted({"cheap": [MockBehavior(text="Tokyo.")]})
    response = chat("What is the capital of Japan?")
    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "Tokyo."
    assert response.headers["X-Route-Tier"] == "cheap"
    assert response.headers["X-Final-Tier"] == "cheap"
    assert response.headers["X-Escalated"] == "false"
    assert response.headers["X-Verification"] == "pass"
    # Zero external calls: only the cheap mock was touched.
    assert len(providers["cheap"].calls) == 1
    assert providers["mid"].calls == []
    assert providers["frontier"].calls == []


def test_escalation_returns_stronger_answer(scripted) -> None:
    scripted(
        {
            "mid": [MockBehavior(kind="malformed_json")],
            "frontier": [MockBehavior(text='{"colors": ["red", "blue", "green"]}')],
        }
    )
    response = chat("List three colors, return only JSON.")
    assert response.status_code == 200
    assert response.headers["X-Route-Tier"] == "mid"
    assert response.headers["X-Final-Tier"] == "frontier"
    assert response.headers["X-Escalated"] == "true"
    assert response.headers["X-Attempts"] == "2"
    assert "mid:fail(invalid_json)" in response.headers["X-Attempt-Trace"]
    assert response.headers["X-Verification"] == "pass"
    assert response.json()["model"] == "mock-frontier"


def test_provider_failure_recovers_at_next_tier(scripted) -> None:
    scripted(
        {
            "cheap": [MockBehavior(kind="server_error", status_code=503)],
            "mid": [MockBehavior(text="Tokyo.")],
        }
    )
    response = chat("What is the capital of Japan?")
    assert response.status_code == 200
    assert response.headers["X-Final-Tier"] == "mid"
    assert "cheap:error" in response.headers["X-Attempt-Trace"]


def test_all_providers_down_returns_clean_502(scripted) -> None:
    scripted(
        {
            "cheap": [MockBehavior(kind="server_error")],
            "mid": [MockBehavior(kind="server_error")],
            "frontier": [MockBehavior(kind="server_error")],
        }
    )
    response = chat("What is the capital of Japan?")
    assert response.status_code == 502
    body = response.json()
    assert "error" in body
    # Clean envelope, never a stack trace or prompt echo.
    assert "Traceback" not in response.text
    assert "capital of Japan" not in response.text


def test_all_providers_timing_out_returns_504(scripted) -> None:
    scripted(
        {
            "cheap": [MockBehavior(kind="timeout")],
            "mid": [MockBehavior(kind="timeout")],
            "frontier": [MockBehavior(kind="timeout")],
        }
    )
    response = chat("What is the capital of Japan?")
    assert response.status_code == 504


def test_risk_flagged_request_goes_straight_to_frontier(scripted) -> None:
    providers = scripted({"frontier": [MockBehavior(text="See a doctor.")]})
    response = chat("I have a fever, what medicine dosage should I take?")
    assert response.status_code == 200
    assert response.headers["X-Route-Tier"] == "frontier"
    assert response.headers["X-Attempts"] == "1"
    assert providers["cheap"].calls == []
    assert providers["mid"].calls == []


def test_usage_reconciles_with_cost_headers(scripted) -> None:
    scripted(
        {
            "cheap": [MockBehavior(text="Tokyo.")],
            "frontier": [MockBehavior(text="See a doctor.")],
        }
    )
    tenant = "integration-tenant"
    first = chat("What is the capital of Japan?", **{"X-Tenant-Id": tenant})
    second = chat(
        "I have a fever, what medicine should I take?", **{"X-Tenant-Id": tenant}
    )
    header_total = float(first.headers["X-Cost-Estimate"]) + float(
        second.headers["X-Cost-Estimate"]
    )
    usage = client.get("/usage", params={"tenant": tenant}).json()["totals"]
    assert usage["requests"] == 2
    assert usage["cost_usd"] == pytest.approx(header_total)


def test_cascade_metrics_move_with_traffic(scripted) -> None:
    scripted(
        {
            "mid": [MockBehavior(kind="malformed_json")],
            "frontier": [MockBehavior(text='{"ok": true}')],
        }
    )
    before = client.get("/v1/cascade/metrics").json()
    chat("Return only JSON with ok true.")
    after = client.get("/v1/cascade/metrics").json()
    assert after["requests"] == before["requests"] + 1
    assert after["escalations"] == before["escalations"] + 1
    assert 0.0 <= after["escalation_rate"] <= 1.0


def test_tenant_isolation_in_usage(scripted) -> None:
    scripted({"cheap": [MockBehavior(text="Tokyo.")]})
    chat("What is the capital of Japan?", **{"X-Tenant-Id": "tenant-a-only"})
    usage_b = client.get("/usage", params={"tenant": "tenant-b-only"}).json()
    assert usage_b["totals"]["requests"] == 0
