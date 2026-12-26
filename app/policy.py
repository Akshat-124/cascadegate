"""Routing policy: typed, validated, loaded from YAML at startup.

Policy is reviewed config, not code: model tiers, provider endpoints,
dated pricing, SLOs, tenant budgets, and cache safety flags. The app
fails fast with a human-readable error when the policy is invalid, so a
bad config can never silently route traffic.

Secrets are never stored in policy. `api_key_env` only names the
environment variable that holds a provider key.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, ValidationError, model_validator

RiskFlag = Literal["pii", "finance", "medical", "legal", "personalized", "time_sensitive"]
REQUIRED_TIERS = ("cheap", "mid", "frontier")

DEFAULT_POLICY_PATH = Path(__file__).with_name("policy.yaml")


class PolicyError(RuntimeError):
    """Raised when the routing policy cannot be loaded or is invalid."""


class Pricing(BaseModel):
    model_config = ConfigDict(extra="forbid")

    currency: Literal["USD"] = "USD"
    input_per_1m_tokens: float = Field(ge=0)
    output_per_1m_tokens: float = Field(ge=0)
    as_of: date


class ProviderConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    base_url: HttpUrl
    api_key_env: str | None = None
    timeout_seconds: float = Field(default=30.0, gt=0)


class TierConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: ProviderConfig
    model: str = Field(min_length=1)
    pricing: Pricing


class RoutingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    default_tier: str
    escalation_order: list[str] = Field(min_length=1)
    max_attempts: int = Field(default=3, ge=1, le=10)


class SloConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_latency_ms: int = Field(gt=0)
    quality_floor: float = Field(ge=0.0, le=1.0)
    max_cost_per_request_usd: float = Field(ge=0)


class TenantConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    monthly_budget_usd: float = Field(ge=0)
    requests_per_minute: int = Field(gt=0)


class CacheConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    ttl_seconds: int = Field(default=3600, gt=0)
    # Per-task TTL overrides (seconds); tasks not listed use ttl_seconds.
    per_task_ttl_seconds: dict[str, int] = Field(default_factory=dict)
    # Cosine similarity at/above which a cached answer may serve a new
    # prompt. Chosen by evals/cache_sweep.py, not guessed (see
    # evals/results/cache-threshold-sweep.md).
    similarity_threshold: float = Field(default=0.90, ge=0.0, le=1.0)
    no_cache_risk_flags: list[RiskFlag] = Field(default_factory=list)


class ResilienceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    breaker_failure_threshold: int = Field(default=3, ge=1)
    breaker_reset_timeout_seconds: float = Field(default=30.0, gt=0)
    max_retries: int = Field(default=2, ge=0, le=5)


class Policy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: Literal[1]
    tiers: dict[str, TierConfig]
    routing: RoutingConfig
    slo: SloConfig
    tenants: dict[str, TenantConfig] = Field(default_factory=dict)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    resilience: ResilienceConfig = Field(default_factory=ResilienceConfig)

    @model_validator(mode="after")
    def check_tier_references(self) -> Policy:
        missing = [tier for tier in REQUIRED_TIERS if tier not in self.tiers]
        if missing:
            raise ValueError(f"tiers missing required tier(s): {', '.join(missing)}")
        if self.routing.default_tier not in self.tiers:
            raise ValueError(
                f"routing.default_tier '{self.routing.default_tier}' is not a defined tier"
            )
        unknown = [t for t in self.routing.escalation_order if t not in self.tiers]
        if unknown:
            raise ValueError(
                f"routing.escalation_order references unknown tier(s): {', '.join(unknown)}"
            )
        if len(set(self.routing.escalation_order)) != len(self.routing.escalation_order):
            raise ValueError("routing.escalation_order contains duplicates")
        return self

    def tier(self, name: str) -> TierConfig:
        return self.tiers[name]

    def tenant(self, name: str = "default") -> TenantConfig | None:
        return self.tenants.get(name) or self.tenants.get("default")


def load_policy(path: str | Path | None = None) -> Policy:
    """Load and validate the routing policy, failing fast on any problem."""
    policy_path = Path(path) if path else DEFAULT_POLICY_PATH
    if not policy_path.is_file():
        raise PolicyError(f"Routing policy file not found: {policy_path}")
    try:
        raw = yaml.safe_load(policy_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise PolicyError(f"Routing policy is not valid YAML ({policy_path}): {exc}") from exc
    if not isinstance(raw, dict):
        raise PolicyError(f"Routing policy must be a YAML mapping: {policy_path}")
    try:
        return Policy.model_validate(raw)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in exc.errors()
        )
        raise PolicyError(f"Invalid routing policy ({policy_path}): {problems}") from exc
