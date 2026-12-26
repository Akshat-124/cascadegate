"""Token and cost accounting.

"Cheaper" is only credible if every request is priced. Each completed
request is priced from provider usage x the dated policy pricing for its
tier, and recorded in a ledger keyed by tenant/tier/model. Cached
requests cost 0 (the cache saved the call); escalated requests cost the
sum of every attempt, so the cascade can never hide its true price.

The ledger is in-memory for v1; the interface is the seam where Redis
counters plug in when the gateway runs more than one replica.
"""

from __future__ import annotations

import threading
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal

from app.policy import Policy, Pricing
from app.providers import TokenUsage


def cost_usd(usage: TokenUsage, pricing: Pricing) -> Decimal:
    """Exact request cost from usage and dated per-1M-token pricing."""
    input_cost = (
        Decimal(usage.prompt_tokens) * Decimal(str(pricing.input_per_1m_tokens))
    ) / Decimal(1_000_000)
    output_cost = (
        Decimal(usage.completion_tokens) * Decimal(str(pricing.output_per_1m_tokens))
    ) / Decimal(1_000_000)
    return input_cost + output_cost


@dataclass
class _Bucket:
    requests: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: Decimal = Decimal(0)
    cached_requests: int = 0
    escalated_requests: int = 0

    def add(
        self,
        usage: TokenUsage,
        cost: Decimal,
        *,
        cached: bool,
        escalated: bool,
    ) -> None:
        self.requests += 1
        self.prompt_tokens += usage.prompt_tokens
        self.completion_tokens += usage.completion_tokens
        self.cost_usd += cost
        self.cached_requests += int(cached)
        self.escalated_requests += int(escalated)

    def as_dict(self) -> dict:
        return {
            "requests": self.requests,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "cost_usd": float(self.cost_usd),
            "cached_requests": self.cached_requests,
            "escalated_requests": self.escalated_requests,
        }


class UsageLedger:
    """Thread-safe in-memory usage counters per tenant, tier, and model."""

    def __init__(self, policy: Policy) -> None:
        self._policy = policy
        self._lock = threading.Lock()
        self._total = _Bucket()
        self._by_tenant: dict[str, _Bucket] = defaultdict(_Bucket)
        self._by_tier: dict[str, _Bucket] = defaultdict(_Bucket)
        self._by_model: dict[str, _Bucket] = defaultdict(_Bucket)

    def price(self, tier: str, usage: TokenUsage) -> Decimal:
        """Cost of one attempt on a tier, from dated policy pricing."""
        return cost_usd(usage, self._policy.tier(tier).pricing)

    def record(
        self,
        *,
        tenant: str,
        tier: str,
        model: str,
        usage: TokenUsage,
        cached: bool = False,
        attempt_costs: list[Decimal] | None = None,
    ) -> Decimal:
        """Price and record one request; returns its total cost in USD.

        Cached requests cost 0. Escalated requests pass every attempt's
        cost so the recorded total is what was actually spent.
        """
        if cached:
            cost = Decimal(0)
        elif attempt_costs is not None:
            cost = sum(attempt_costs, Decimal(0))
        else:
            cost = cost_usd(usage, self._policy.tier(tier).pricing)
        escalated = attempt_costs is not None and len(attempt_costs) > 1
        with self._lock:
            for bucket in (
                self._total,
                self._by_tenant[tenant],
                self._by_tier[tier],
                self._by_model[model],
            ):
                bucket.add(usage, cost, cached=cached, escalated=escalated)
        return cost

    def tenant_cost(self, tenant: str) -> Decimal:
        """Total recorded spend for one tenant (budget enforcement)."""
        with self._lock:
            bucket = self._by_tenant.get(tenant)
            return bucket.cost_usd if bucket else Decimal(0)

    def summary(self, tenant: str | None = None) -> dict:
        with self._lock:
            if tenant is not None:
                bucket = self._by_tenant.get(tenant, _Bucket())
                return {
                    "tenant": tenant,
                    "totals": bucket.as_dict(),
                    "pricing_as_of": self._pricing_dates(),
                }
            return {
                "totals": self._total.as_dict(),
                "by_tenant": {k: v.as_dict() for k, v in sorted(self._by_tenant.items())},
                "by_tier": {k: v.as_dict() for k, v in sorted(self._by_tier.items())},
                "by_model": {k: v.as_dict() for k, v in sorted(self._by_model.items())},
                "pricing_as_of": self._pricing_dates(),
            }

    def _pricing_dates(self) -> dict[str, str]:
        return {
            name: tier.pricing.as_of.isoformat()
            for name, tier in sorted(self._policy.tiers.items())
        }
