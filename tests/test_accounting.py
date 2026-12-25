from decimal import Decimal

from fastapi.testclient import TestClient

from app.accounting import UsageLedger, cost_usd
from app.main import app
from app.policy import Pricing, load_policy
from app.providers import TokenUsage

client = TestClient(app)


def test_cost_math_from_dated_pricing() -> None:
    pricing = Pricing(
        input_per_1m_tokens=2.50,
        output_per_1m_tokens=10.00,
        as_of="2026-12-24",
    )
    cost = cost_usd(TokenUsage(prompt_tokens=1000, completion_tokens=500), pricing)
    # 1000 * $2.50/1M + 500 * $10/1M = $0.0025 + $0.005
    assert cost == Decimal("0.0075")


def test_cached_request_costs_zero() -> None:
    ledger = UsageLedger(load_policy())
    cost = ledger.record(
        tenant="t1",
        tier="frontier",
        model="example/frontier-model",
        usage=TokenUsage(prompt_tokens=1000, completion_tokens=500),
        cached=True,
    )
    assert cost == Decimal(0)
    totals = ledger.summary()["totals"]
    assert totals["cost_usd"] == 0.0
    assert totals["cached_requests"] == 1
    assert totals["total_tokens"] == 1500


def test_escalated_request_costs_sum_of_attempts() -> None:
    ledger = UsageLedger(load_policy())
    cheap_attempt = Decimal("0.0001")
    frontier_attempt = Decimal("0.0075")
    cost = ledger.record(
        tenant="t1",
        tier="frontier",
        model="example/frontier-model",
        usage=TokenUsage(prompt_tokens=1000, completion_tokens=500),
        attempt_costs=[cheap_attempt, frontier_attempt],
    )
    assert cost == Decimal("0.0076")
    totals = ledger.summary()["totals"]
    assert totals["cost_usd"] == 0.0076
    assert totals["escalated_requests"] == 1


def test_summary_breaks_down_by_tenant_tier_model_with_pricing_dates() -> None:
    ledger = UsageLedger(load_policy())
    ledger.record(
        tenant="acme",
        tier="mid",
        model="example/mid-model",
        usage=TokenUsage(prompt_tokens=2000, completion_tokens=1000),
    )
    summary = ledger.summary()
    # mid pricing: 2000 * $0.50/1M + 1000 * $1.50/1M = $0.001 + $0.0015
    assert summary["totals"]["cost_usd"] == 0.0025
    assert summary["by_tenant"]["acme"]["requests"] == 1
    assert summary["by_tier"]["mid"]["total_tokens"] == 3000
    assert summary["by_model"]["example/mid-model"]["requests"] == 1
    assert summary["pricing_as_of"]["mid"] == "2026-12-24"
    assert set(summary["pricing_as_of"]) == {"cheap", "mid", "frontier"}


def test_usage_endpoint_totals_reconcile_with_request_costs() -> None:
    tenant = "reconcile-test-tenant"
    costs = []
    for content in (
        "What is the capital of Japan?",  # cheap tier, $0 example pricing
        "I have a fever, what medicine dosage?",  # frontier tier, priced
    ):
        response = client.post(
            "/v1/chat/completions",
            headers={"X-Tenant-Id": tenant},
            json={
                "model": "cascadegate/auto",
                "messages": [{"role": "user", "content": content}],
            },
        )
        assert response.status_code == 200
        costs.append(Decimal(response.headers["X-Cost-Estimate"]))

    usage = client.get("/usage", params={"tenant": tenant})
    assert usage.status_code == 200
    body = usage.json()
    assert body["totals"]["requests"] == 2
    assert Decimal(str(body["totals"]["cost_usd"])) == sum(costs, Decimal(0))
    assert body["pricing_as_of"]["frontier"] == "2026-12-24"
    # Frontier request must actually be priced, not silently zero.
    assert costs[1] > 0


def test_usage_endpoint_full_summary_shape() -> None:
    response = client.get("/v1/usage")
    assert response.status_code == 200
    body = response.json()
    assert {"totals", "by_tenant", "by_tier", "by_model", "pricing_as_of"} <= set(body)
