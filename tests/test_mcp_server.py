"""MCP server (#19): list/call all three tools, budget + cache rules,
usage identical to the HTTP /usage endpoint."""

import json
import subprocess
import sys
from decimal import Decimal

from fastapi.testclient import TestClient

from app import main as gateway
from app.mcp_server import CascadeGateTools, McpServer
from app.providers import TokenUsage

client = TestClient(gateway.app)


def embedded_tools() -> CascadeGateTools:
    """Tools bound to the gateway's own state (same ledger as HTTP)."""
    return CascadeGateTools(
        policy=gateway.policy,
        router=gateway.router,
        ledger=gateway.ledger,
        cache=gateway.cache,
    )


def rpc(server: McpServer, method: str, params=None, request_id=1):
    return server.handle(
        {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}
    )


def test_mcp_client_can_list_and_call_all_three_tools() -> None:
    server = McpServer(embedded_tools())
    init = rpc(server, "initialize")
    assert init["result"]["serverInfo"]["name"] == "cascadegate"
    listed = rpc(server, "tools/list")
    names = [tool["name"] for tool in listed["result"]["tools"]]
    assert names == ["estimate_cost", "explain_route", "get_usage"]
    for name, arguments in (
        ("estimate_cost", {"prompt": "What is the capital of France?"}),
        ("explain_route", {"prompt": "What is the capital of France?"}),
        ("get_usage", {}),
    ):
        response = rpc(
            server, "tools/call", {"name": name, "arguments": arguments}
        )
        assert response["result"]["isError"] is False
        assert response["result"]["structuredContent"]


def test_explain_route_matches_gateway_routing() -> None:
    tools = embedded_tools()
    simple = tools.explain_route({"prompt": "What is the capital of France?"})
    assert simple["tier"] == "cheap"
    assert simple["cache"] == "eligible"
    risky = tools.explain_route(
        {"prompt": "I have chest pain, what medicine should I take?"}
    )
    assert risky["tier"] == "frontier"
    assert "medical" in risky["risk_flags"]
    # No-cache rule cannot be bypassed via MCP.
    assert risky["cache"] == "bypass"


def test_estimate_cost_reports_budget_and_never_spends() -> None:
    tools = embedded_tools()
    before = gateway.ledger.tenant_cost("default")
    estimate = tools.estimate_cost(
        {"prompt": "Explain quantum computing in detail", "tenant": "default"}
    )
    assert estimate["estimated_cost_usd"] >= 0
    assert estimate["frontier_cost_usd"] >= estimate["estimated_cost_usd"]
    assert estimate["pricing_as_of"]
    assert estimate["allowed"] is True
    # Read-only: estimating must not record spend.
    assert gateway.ledger.tenant_cost("default") == before


def test_over_budget_tenant_is_not_allowed() -> None:
    tools = embedded_tools()
    tenant = "mcp-over-budget"
    # Spend past the default-policy budget directly in the ledger.
    gateway.ledger.record(
        tenant=tenant,
        tier="frontier",
        model="mock-frontier",
        usage=TokenUsage(0, 0),
        attempt_costs=[Decimal("1000")],
    )
    estimate = tools.estimate_cost(
        {"prompt": "What is the capital of France?", "tenant": tenant}
    )
    assert estimate["allowed"] is False
    assert estimate["tenant_spent_usd"] >= estimate["tenant_budget_usd"]


def test_get_usage_matches_http_usage_endpoint() -> None:
    client.post(
        "/v1/chat/completions",
        headers={"X-Tenant-Id": "mcp-usage-check"},
        json={
            "model": "cascadegate/auto",
            "messages": [{"role": "user", "content": "Say hello to the team"}],
        },
    )
    http_usage = client.get(
        "/usage", params={"tenant": "mcp-usage-check"}
    ).json()
    mcp_usage = embedded_tools().get_usage({"tenant": "mcp-usage-check"})
    assert mcp_usage == http_usage


def test_stdio_server_end_to_end() -> None:
    """A real MCP client conversation over stdio subprocess pipes."""
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "explain_route",
                "arguments": {"prompt": "What is 2 + 2?"},
            },
        },
    ]
    proc = subprocess.run(
        [sys.executable, "-m", "app.mcp_server"],
        input="\n".join(json.dumps(r) for r in requests) + "\n",
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    responses = [json.loads(line) for line in proc.stdout.splitlines()]
    assert [r["id"] for r in responses] == [1, 2, 3]
    tools = responses[1]["result"]["tools"]
    assert len(tools) == 3
    explained = responses[2]["result"]["structuredContent"]
    assert explained["tier"] in {"cheap", "mid", "frontier"}
