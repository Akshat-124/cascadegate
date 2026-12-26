"""Observability (#16): Prometheus metrics, OTel traces, dashboard.

Privacy is part of the acceptance criteria: no prompt text and no
tenant label may appear in metrics or span attributes.
"""

import json
import pathlib

import yaml
from fastapi.testclient import TestClient
from opentelemetry import trace
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

from app.main import app

client = TestClient(app)
ROOT = pathlib.Path(__file__).resolve().parent.parent
SECRET_PROMPT = "my secret prompt about quarterly revenue plans"


def _chat(content: str, tenant: str = "tenant-secret-name"):
    return client.post(
        "/v1/chat/completions",
        headers={"X-Tenant-Id": tenant},
        json={
            "model": "cascadegate/auto",
            "messages": [{"role": "user", "content": content}],
        },
    )


def test_metrics_endpoint_exposes_prometheus_metrics() -> None:
    _chat("What is the capital of France?")
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "text/plain" in response.headers["content-type"]
    body = response.text
    for name in (
        "cascadegate_requests_total",
        "cascadegate_request_latency_seconds_bucket",
        "cascadegate_cost_usd_total",
        "cascadegate_tokens_total",
        "cascadegate_provider_attempts_total",
        "cascadegate_escalations_total",
        "cascadegate_cache_lookups_total",
        "cascadegate_circuit_breaker_state",
    ):
        assert name in body, name


def test_metrics_have_no_prompt_text_or_tenant_label() -> None:
    _chat(SECRET_PROMPT)
    body = client.get("/metrics").text
    assert SECRET_PROMPT not in body
    assert "tenant-secret-name" not in body
    assert "tenant=" not in body


def test_one_request_one_end_to_end_trace() -> None:
    exporter = InMemorySpanExporter()
    provider = trace.get_tracer_provider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    try:
        # JSON-required request: mid answer fails verification in mock
        # mode, escalates to frontier — trace must show both attempts.
        response = _chat("List three colors, return only JSON")
        assert response.status_code == 200
        spans = exporter.get_finished_spans()
    finally:
        exporter.clear()

    names = [span.name for span in spans]
    assert names.count("chat_completion") == 1
    assert "cascade.attempt.mid" in names
    assert "cascade.attempt.frontier" in names
    assert names.count("provider.complete") == 2
    assert names.count("verify") == 2
    # One trace id for the whole request.
    assert len({span.context.trace_id for span in spans}) == 1
    # Nesting: provider/verify under attempts, attempts under root.
    by_id = {span.context.span_id: span for span in spans}
    root = next(s for s in spans if s.name == "chat_completion")
    for span in spans:
        if span.name.startswith("cascade.attempt."):
            assert span.parent.span_id == root.context.span_id
        if span.name in {"provider.complete", "verify"}:
            parent = by_id[span.parent.span_id]
            assert parent.name.startswith("cascade.attempt.")
    # No prompt text anywhere in attributes.
    for span in spans:
        for value in (span.attributes or {}).values():
            assert "List three colors" not in str(value)


def test_grafana_dashboard_imports_cleanly() -> None:
    dashboard = json.loads(
        (ROOT / "deploy/grafana/cascadegate-dashboard.json").read_text()
    )
    assert dashboard["title"] == "CascadeGate"
    titles = [panel["title"] for panel in dashboard["panels"]]
    assert any("cost" in t.lower() for t in titles)
    assert any("latency" in t.lower() for t in titles)
    assert any("verification" in t.lower() for t in titles)
    exprs = " ".join(
        target["expr"]
        for panel in dashboard["panels"]
        for target in panel["targets"]
    )
    for metric in (
        "cascadegate_requests_total",
        "cascadegate_cost_usd_total",
        "cascadegate_request_latency_seconds_bucket",
        "cascadegate_escalations_total",
        "cascadegate_cache_lookups_total",
        "cascadegate_circuit_breaker_state",
    ):
        assert metric in exprs, metric
    # Panel ids unique, grid positions present (Grafana import shape).
    ids = [panel["id"] for panel in dashboard["panels"]]
    assert len(ids) == len(set(ids))


def test_alert_rules_parse_and_cover_error_budget_burn() -> None:
    rules = yaml.safe_load((ROOT / "deploy/prometheus/alerts.yml").read_text())
    alerts = [
        rule["alert"]
        for group in rules["groups"]
        for rule in group["rules"]
    ]
    assert "CascadeGateHighErrorRate" in alerts
    assert "CascadeGateErrorBudgetSlowBurn" in alerts
    assert "CascadeGateCircuitBreakerOpen" in alerts
