"""CascadeGate as an MCP server (#19).

Agents should check cost and routing before spending tokens. This
exposes three **read-only** tools over the Model Context Protocol
(stdio transport, newline-delimited JSON-RPC):

- ``estimate_cost`` — route + estimated USD cost before sending
- ``explain_route`` — which tier/model and why, cache eligibility
- ``get_usage`` — the same totals as the HTTP ``GET /usage`` endpoint

Safety: tools never call a provider, never read or write the semantic
cache, and cannot bypass tenant budget or no-cache rules — a tenant
over budget gets ``allowed: false`` from ``estimate_cost``, and
risk-flagged/personalized prompts report ``cache: "bypass"`` exactly
like the HTTP gateway. Prompt text is used only to classify the
request in-process; it is never logged or returned.

Usage consistency: when embedded with the gateway's own ledger,
``get_usage`` returns identical numbers to ``GET /usage``. As a
standalone process (``python -m app.mcp_server``), set
``CASCADEGATE_URL`` to a running gateway and ``get_usage`` proxies its
``/usage`` endpoint so numbers match the live service; routing/cost
estimates are computed locally from the same policy file either way.
"""

from __future__ import annotations

import json
import os
import sys
from decimal import Decimal
from typing import Any, TextIO

import httpx

from app import __version__
from app.accounting import UsageLedger
from app.cache import SemanticCache
from app.config import Settings
from app.policy import Policy, load_policy
from app.providers import ProviderMessage, TokenUsage
from app.router import RulesRouter

PROTOCOL_VERSION = "2024-11-05"

TOOLS: list[dict[str, Any]] = [
    {
        "name": "estimate_cost",
        "description": (
            "Estimate the USD cost of a prompt before sending it: routed "
            "tier/model, token estimate, cost at the routed tier vs "
            "frontier, cache eligibility, and whether the tenant budget "
            "allows the request. Read-only; calls no provider."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string"},
                "tenant": {"type": "string", "default": "default"},
                "task_hint": {
                    "type": "string",
                    "enum": ["qa", "code", "math", "reasoning", "json"],
                },
                "expected_output_tokens": {
                    "type": "integer",
                    "default": 256,
                    "minimum": 1,
                },
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "explain_route",
        "description": (
            "Explain how CascadeGate would route a prompt: tier, model, "
            "reason, risk flags, and cache eligibility. Read-only."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string"},
                "task_hint": {
                    "type": "string",
                    "enum": ["qa", "code", "math", "reasoning", "json"],
                },
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "get_usage",
        "description": (
            "Token/cost usage totals, identical to the HTTP GET /usage "
            "endpoint. Optionally filter to one tenant."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"tenant": {"type": "string"}},
        },
    },
]


class CascadeGateTools:
    """The three read-only tools, bound to gateway state."""

    def __init__(
        self,
        *,
        policy: Policy,
        router: RulesRouter,
        ledger: UsageLedger,
        cache: SemanticCache,
        gateway_url: str | None = None,
    ) -> None:
        self._policy = policy
        self._router = router
        self._ledger = ledger
        self._cache = cache
        self._gateway_url = gateway_url.rstrip("/") if gateway_url else None

    def _decide(self, prompt: str, task_hint: str | None):
        messages = [ProviderMessage(role="user", content=prompt)]
        return self._router.decide(messages, task_hint=task_hint)

    def explain_route(self, arguments: dict[str, Any]) -> dict[str, Any]:
        prompt = str(arguments["prompt"])
        decision = self._decide(prompt, arguments.get("task_hint"))
        cacheable = self._cache.cacheable(prompt, decision.features)
        return {
            "tier": decision.tier,
            "model": decision.model,
            "reason": decision.reason,
            "task_type": decision.features.task_type,
            "risk_flags": list(decision.features.risk_flags),
            "requires_json": decision.features.requires_json,
            "token_estimate": decision.features.token_estimate,
            "cache": "eligible" if cacheable else "bypass",
        }

    def estimate_cost(self, arguments: dict[str, Any]) -> dict[str, Any]:
        prompt = str(arguments["prompt"])
        tenant = str(arguments.get("tenant") or "default")[:64]
        output_tokens = int(arguments.get("expected_output_tokens") or 256)
        decision = self._decide(prompt, arguments.get("task_hint"))
        usage = TokenUsage(
            prompt_tokens=decision.features.token_estimate,
            completion_tokens=output_tokens,
        )
        routed_cost = self._ledger.price(decision.tier, usage)
        frontier_tier = self._policy.routing.escalation_order[-1]
        frontier_cost = self._ledger.price(frontier_tier, usage)
        cacheable = self._cache.cacheable(prompt, decision.features)

        # Same budget rule as the HTTP gateway: over budget means the
        # request would be rejected with 429 (cache hits stay free).
        tenant_config = self._policy.tenant(tenant)
        spent = self._spent(tenant)
        budget = (
            Decimal(str(tenant_config.monthly_budget_usd))
            if tenant_config is not None
            else None
        )
        allowed = budget is None or spent < budget
        return {
            "tier": decision.tier,
            "model": decision.model,
            "reason": decision.reason,
            "prompt_tokens_estimate": usage.prompt_tokens,
            "expected_output_tokens": output_tokens,
            "estimated_cost_usd": float(routed_cost),
            "frontier_cost_usd": float(frontier_cost),
            "pricing_as_of": self._policy.tier(
                decision.tier
            ).pricing.as_of.isoformat(),
            "cache": "eligible" if cacheable else "bypass",
            "tenant": tenant,
            "tenant_spent_usd": float(spent),
            "tenant_budget_usd": float(budget) if budget is not None else None,
            "allowed": allowed,
            "note": (
                "Estimate from dated example pricing in policy.yaml; "
                "actual cost depends on provider usage and escalation."
            ),
        }

    def _spent(self, tenant: str) -> Decimal:
        if self._gateway_url:
            usage = self.get_usage({"tenant": tenant})
            return Decimal(str(usage["totals"]["cost_usd"]))
        return self._ledger.tenant_cost(tenant)

    def get_usage(self, arguments: dict[str, Any]) -> dict[str, Any]:
        tenant = arguments.get("tenant")
        if self._gateway_url:
            params = {"tenant": tenant} if tenant else {}
            response = httpx.get(
                f"{self._gateway_url}/usage", params=params, timeout=10.0
            )
            response.raise_for_status()
            return response.json()
        return self._ledger.summary(tenant=tenant)

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        handlers = {
            "estimate_cost": self.estimate_cost,
            "explain_route": self.explain_route,
            "get_usage": self.get_usage,
        }
        if name not in handlers:
            raise ValueError(f"Unknown tool: {name}")
        return handlers[name](arguments or {})


class McpServer:
    """Minimal MCP stdio server: initialize, tools/list, tools/call."""

    def __init__(self, tools: CascadeGateTools) -> None:
        self._tools = tools

    def handle(self, message: dict[str, Any]) -> dict[str, Any] | None:
        method = message.get("method", "")
        request_id = message.get("id")
        if request_id is None:  # notification, e.g. notifications/initialized
            return None
        try:
            result = self._dispatch(method, message.get("params") or {})
        except Exception as exc:  # clean JSON-RPC error, never a trace
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {"code": -32602, "message": str(exc)},
            }
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    def _dispatch(self, method: str, params: dict[str, Any]) -> Any:
        if method == "initialize":
            return {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "cascadegate", "version": __version__},
            }
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": TOOLS}
        if method == "tools/call":
            output = self._tools.call(
                params.get("name", ""), params.get("arguments") or {}
            )
            return {
                "content": [
                    {"type": "text", "text": json.dumps(output, indent=2)}
                ],
                "structuredContent": output,
                "isError": False,
            }
        raise ValueError(f"Method not found: {method}")

    def serve(
        self, stdin: TextIO = sys.stdin, stdout: TextIO = sys.stdout
    ) -> None:
        for line in stdin:
            line = line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except ValueError:
                continue
            response = self.handle(message)
            if response is not None:
                stdout.write(json.dumps(response) + "\n")
                stdout.flush()


def build_tools() -> CascadeGateTools:
    settings = Settings.from_env()
    policy = load_policy(settings.policy_path)
    return CascadeGateTools(
        policy=policy,
        router=RulesRouter(policy),
        ledger=UsageLedger(policy),
        cache=SemanticCache(policy.cache),
        gateway_url=os.environ.get("CASCADEGATE_URL") or None,
    )


def main() -> None:
    McpServer(build_tools()).serve()


if __name__ == "__main__":
    main()
