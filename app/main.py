"""CascadeGate API entrypoint.

OpenAI-compatible `POST /v1/chat/completions` surface with request IDs,
structured logging, and the standard error envelope. The rules router
(#6) picks a tier per request and explains it in X-Route-* headers;
requests round-trip through the deterministic mock provider by default,
or the OpenAI-compatible HTTP adapter with PROVIDER_MODE=http. Mock
answers are labelled as mock output, never presented as real responses.
"""

from __future__ import annotations

import time
import uuid
from decimal import Decimal

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from app import __version__
from app.accounting import UsageLedger
from app.cache import InMemoryCacheStore, RedisCacheStore, SemanticCache
from app.cascade import Cascade
from app.config import Settings
from app.errors import http_exception_handler, validation_exception_handler
from app.http_provider import OpenAICompatibleProvider
from app.learned_router import LearnedRouter, LearnedRouterError
from app.middleware import RequestContextMiddleware
from app.observability import CONTENT_TYPE_LATEST, get_tracer, metrics, setup_tracing
from app.policy import load_policy
from app.providers import (
    MockProvider,
    Provider,
    ProviderError,
    ProviderMessage,
    ProviderRefusalError,
    ProviderTimeoutError,
    TokenUsage,
)
from app.resilience import CircuitBreaker, RateLimiter, ResilientProvider
from app.router import RulesRouter
from app.schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    Choice,
    Usage,
)

settings = Settings.from_env()
setup_tracing(settings.app_name)

# Fail fast: an invalid routing policy must stop startup, never route traffic.
policy = load_policy(settings.policy_path)
router = RulesRouter(policy)
# Learned router (#15) behind a feature flag: ROUTER_MODE=rules
# (default) | learned | shadow. Shadow keeps rules decisions and only
# records what the learned router would have chosen. Artifact load
# failure falls back to rules, never to a broken gateway.
learned_router: LearnedRouter | None = None
router_mode = settings.router_mode
if router_mode in {"learned", "shadow"}:
    try:
        learned_router = LearnedRouter.from_path(
            settings.learned_router_path, policy
        )
    except LearnedRouterError:
        learned_router = None
        router_mode = "rules"
elif router_mode != "rules":
    raise RuntimeError(
        f"Unknown ROUTER_MODE '{router_mode}'; expected 'rules', 'learned', or 'shadow'"
    )
shadow_metrics = {"total": 0, "agree": 0}
ledger = UsageLedger(policy)
# PROVIDER_MODE=mock (default) serves deterministically and free, one mock
# per tier; PROVIDER_MODE=http serves each tier through its policy endpoint
# via the OpenAI-compatible adapter.
if settings.provider_mode == "http":
    providers: dict[str, Provider] = {
        name: OpenAICompatibleProvider.from_tier(tier)
        for name, tier in policy.tiers.items()
    }
elif settings.provider_mode == "mock":
    providers = {
        name: MockProvider(name=f"mock-{name}", model=f"mock-{name}")
        for name in policy.tiers
    }
else:
    raise RuntimeError(
        f"Unknown PROVIDER_MODE '{settings.provider_mode}'; expected 'mock' or 'http'"
    )
# Resilience (#14): every provider sits behind a circuit breaker with
# jittered retries for transient failures; the cascade escalates when
# a breaker is open. Per-tenant rate limits apply at the edge.
breakers = {
    name: CircuitBreaker(
        name=provider.name,
        failure_threshold=policy.resilience.breaker_failure_threshold,
        reset_timeout_seconds=policy.resilience.breaker_reset_timeout_seconds,
    )
    for name, provider in providers.items()
}
providers = {
    name: ResilientProvider(
        provider,
        breakers[name],
        max_retries=policy.resilience.max_retries,
    )
    for name, provider in providers.items()
}
rate_limiter = RateLimiter()
cascade = Cascade(providers=providers, policy=policy, ledger=ledger)
# Semantic cache (#13): in-memory by default, Redis with
# CACHE_BACKEND=redis (docker-compose). Redis unreachable at startup
# degrades to in-memory; cache failures never become user errors.
if settings.cache_backend == "redis":
    try:
        cache_store = RedisCacheStore.from_url(settings.redis_url)
    except Exception:
        cache_store = InMemoryCacheStore()
elif settings.cache_backend == "memory":
    cache_store = InMemoryCacheStore()
else:
    raise RuntimeError(
        f"Unknown CACHE_BACKEND '{settings.cache_backend}'; expected 'memory' or 'redis'"
    )
cache = SemanticCache(policy.cache, store=cache_store)

app = FastAPI(
    title="CascadeGate",
    description=(
        "SLO-aware LLM routing gateway: cheap-first cascade, deterministic "
        "verification, and eval-proven cost/quality trade-offs."
    ),
    version=__version__,
)
app.add_middleware(RequestContextMiddleware)
app.add_exception_handler(RequestValidationError, validation_exception_handler)
app.add_exception_handler(StarletteHTTPException, http_exception_handler)


@app.get("/healthz", tags=["ops"])
def healthz() -> dict[str, str]:
    """Liveness probe used by Docker, Compose, and Kubernetes."""
    return {"status": "ok", "service": settings.app_name, "version": __version__}


@app.get("/", tags=["ops"])
def root() -> dict[str, str]:
    return {
        "service": settings.app_name,
        "version": __version__,
        "environment": settings.environment,
        "docs": "/docs",
        "health": "/healthz",
        "chat_completions": "/v1/chat/completions",
        "policy": "/v1/policy",
        "usage": "/usage",
    }


@app.get("/v1/policy", tags=["ops"])
def policy_summary() -> dict:
    """Effective routing policy summary. Contains no secrets: provider keys
    are referenced by environment-variable name only and never exposed."""
    return {
        "version": policy.version,
        "tiers": {
            name: {
                "provider": tier.provider.name,
                "model": tier.model,
                "pricing": {
                    "currency": tier.pricing.currency,
                    "input_per_1m_tokens": tier.pricing.input_per_1m_tokens,
                    "output_per_1m_tokens": tier.pricing.output_per_1m_tokens,
                    "as_of": tier.pricing.as_of.isoformat(),
                },
            }
            for name, tier in policy.tiers.items()
        },
        "routing": policy.routing.model_dump(),
        "slo": policy.slo.model_dump(),
        "cache": policy.cache.model_dump(),
    }


@app.get("/usage", tags=["ops"])
@app.get("/v1/usage", tags=["ops"])
def usage_summary(tenant: str | None = None) -> dict:
    """Token/cost totals per tenant, tier, and model, with pricing dates."""
    return ledger.summary(tenant=tenant)


@app.get("/v1/cascade/metrics", tags=["ops"])
def cascade_metrics() -> dict:
    """Cascade counters, including the escalation rate metric."""
    return cascade.metrics.snapshot()


@app.get("/v1/cache/metrics", tags=["ops"])
def cache_metrics() -> dict:
    """Semantic cache counters, including the hit-rate metric."""
    return cache.metrics.snapshot()


@app.get("/v1/router/metrics", tags=["ops"])
def router_metrics() -> dict:
    """Active router mode and shadow agreement with the learned router."""
    total = shadow_metrics["total"]
    return {
        "mode": router_mode,
        "learned_router_version": (
            learned_router.version if learned_router else None
        ),
        "shadow_total": total,
        "shadow_agree": shadow_metrics["agree"],
        "shadow_agreement_rate": shadow_metrics["agree"] / total if total else 0.0,
    }


@app.get("/v1/resilience/metrics", tags=["ops"])
def resilience_metrics() -> dict:
    """Circuit breaker states, retry counts, and rate-limit rejections."""
    return {
        "circuit_breakers": {
            tier: breaker.snapshot() for tier, breaker in breakers.items()
        },
        "retries": {
            tier: provider.retries
            for tier, provider in providers.items()
            if isinstance(provider, ResilientProvider)
        },
        "rate_limiter": rate_limiter.snapshot(),
    }


@app.get("/metrics", tags=["ops"], include_in_schema=False)
def prometheus_metrics() -> Response:
    """Prometheus exposition. No prompt text, no tenant labels (#16)."""
    metrics.set_breaker_states(
        {tier: breaker.state for tier, breaker in breakers.items()}
    )
    return Response(content=metrics.render(), media_type=CONTENT_TYPE_LATEST)


@app.post(
    "/v1/chat/completions",
    response_model=ChatCompletionResponse,
    tags=["chat"],
)
async def create_chat_completion(
    payload: ChatCompletionRequest, request: Request, response: Response
) -> ChatCompletionResponse:
    if payload.stream:
        raise HTTPException(
            status_code=400,
            detail="Streaming is not supported yet; send stream=false.",
        )
    started_at = time.perf_counter()
    root_ctx = get_tracer().start_as_current_span("chat_completion")
    root_span = root_ctx.__enter__()

    messages = [
        ProviderMessage(role=message.role, content=message.content)
        for message in payload.messages
    ]
    task_hint = request.headers.get("X-Task-Type")
    if router_mode == "learned" and learned_router is not None:
        decision = learned_router.decide(messages, task_hint=task_hint)
    else:
        decision = router.decide(messages, task_hint=task_hint)
        if router_mode == "shadow" and learned_router is not None:
            shadow = learned_router.decide(messages, task_hint=task_hint)
            shadow_metrics["total"] += 1
            if shadow.tier == decision.tier:
                shadow_metrics["agree"] += 1
            response.headers["X-Shadow-Route-Tier"] = shadow.tier
    response.headers["X-Router-Mode"] = router_mode
    # Every response explains its route in headers; reasons never contain
    # prompt text.
    response.headers["X-Route-Tier"] = decision.tier
    response.headers["X-Route-Model"] = decision.model
    response.headers["X-Route-Reason"] = decision.reason
    root_span.set_attribute("cascadegate.route_tier", decision.tier)
    root_span.set_attribute("cascadegate.router_mode", router_mode)
    root_span.set_attribute("cascadegate.task_type", decision.features.task_type)

    tenant = (request.headers.get("X-Tenant-Id") or "default")[:64]
    tenant_config = policy.tenant(tenant)
    if tenant_config is not None:
        allowed, retry_after = rate_limiter.allow(
            tenant, tenant_config.requests_per_minute
        )
        if not allowed:
            metrics.record_rejection("rate_limit")
            root_ctx.__exit__(None, None, None)
            raise HTTPException(
                status_code=429,
                detail=(
                    f"Rate limit exceeded for tenant '{tenant}': "
                    f"{tenant_config.requests_per_minute} requests/minute. "
                    f"Retry after {retry_after:.0f}s."
                ),
                headers={"Retry-After": str(int(retry_after) + 1)},
            )
    prompt_text = next(
        (m.content for m in reversed(messages) if m.role == "user"), ""
    )
    # Semantic cache (#13): risk-flagged/personalized/time-sensitive
    # requests bypass entirely; hits cost 0 and skip the cascade.
    cached = cache.lookup(
        tenant=tenant, prompt=prompt_text, features=decision.features
    )
    if cached is not None:
        ledger.record(
            tenant=tenant,
            tier=cached.tier,
            model=cached.model,
            usage=TokenUsage(0, 0),
            cached=True,
        )
        response.headers["X-Cache"] = "hit"
        response.headers["X-Cost-Estimate"] = "0"
        response.headers["X-Final-Tier"] = cached.tier
        response.headers["X-Attempts"] = "0"
        response.headers["X-Escalated"] = "false"
        response.headers["X-Attempt-Trace"] = "cache:hit"
        response.headers["X-Verification"] = "pass"
        metrics.record_chat(
            route_tier=decision.tier,
            final_tier=cached.tier,
            cache="hit",
            verification="pass",
            status=200,
            latency_seconds=time.perf_counter() - started_at,
            cost_usd=Decimal(0),
            prompt_tokens=0,
            completion_tokens=0,
            escalated=False,
            attempts=[],
            failure_codes=[],
        )
        root_span.set_attribute("cascadegate.cache", "hit")
        root_ctx.__exit__(None, None, None)
        return ChatCompletionResponse(
            id=f"chatcmpl-{uuid.uuid4().hex}",
            created=int(time.time()),
            model=cached.model,
            choices=[
                Choice(
                    index=0,
                    message=ChatMessage(role="assistant", content=cached.answer),
                    finish_reason="stop",
                )
            ],
            usage=Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0),
        )
    response.headers["X-Cache"] = (
        "miss" if cache.cacheable(prompt_text, decision.features) else "bypass"
    )

    # Budget limit: clear 429, never a silent downgrade. Cache hits
    # above are free and already served.
    if tenant_config is not None:
        spent = ledger.tenant_cost(tenant)
        if spent >= tenant_config.monthly_budget_usd:
            metrics.record_rejection("budget")
            root_ctx.__exit__(None, None, None)
            raise HTTPException(
                status_code=429,
                detail=(
                    f"Monthly budget exceeded for tenant '{tenant}': "
                    f"spent ${spent:.4f} of "
                    f"${tenant_config.monthly_budget_usd:.2f} budget."
                ),
            )

    try:
        outcome = await cascade.run(
            decision=decision,
            messages=messages,
            temperature=payload.temperature,
            max_tokens=payload.max_tokens,
            request_id=getattr(request.state, "request_id", None),
        )
    except ProviderError as exc:
        status_code = (
            504
            if isinstance(exc, ProviderTimeoutError)
            else 400
            if isinstance(exc, ProviderRefusalError)
            else 502
        )
        metrics.record_chat(
            route_tier=decision.tier,
            final_tier="none",
            cache=response.headers.get("X-Cache", "bypass"),
            verification="none",
            status=status_code,
            latency_seconds=time.perf_counter() - started_at,
            cost_usd=Decimal(0),
            prompt_tokens=0,
            completion_tokens=0,
            escalated=False,
            attempts=[],
            failure_codes=[type(exc).__name__],
        )
        root_ctx.__exit__(None, None, None)
        # Typed provider failure; clients get the clean message, never a trace.
        raise HTTPException(status_code=status_code, detail=str(exc)) from exc
    result = outcome.result

    # Only verified answers enter the cache: a bad cheap answer must
    # never poison later requests.
    if outcome.verification.passed:
        cache.store(
            tenant=tenant,
            prompt=prompt_text,
            features=decision.features,
            answer=result.text,
            model=result.model,
            tier=outcome.final_tier,
        )
    cost = ledger.record(
        tenant=tenant,
        tier=outcome.final_tier,
        model=result.model,
        usage=outcome.total_usage,
        attempt_costs=[attempt.cost_usd for attempt in outcome.attempts],
    )
    response.headers["X-Cost-Estimate"] = format(cost.normalize(), "f")
    response.headers["X-Final-Tier"] = outcome.final_tier
    response.headers["X-Attempts"] = str(len(outcome.attempts))
    response.headers["X-Escalated"] = "true" if outcome.escalated else "false"
    response.headers["X-Attempt-Trace"] = outcome.trace
    verification = outcome.verification
    response.headers["X-Verification"] = "pass" if verification.passed else "fail"
    if verification.failures:
        response.headers["X-Verification-Failures"] = ",".join(verification.failures)
    metrics.record_chat(
        route_tier=decision.tier,
        final_tier=outcome.final_tier,
        cache=response.headers.get("X-Cache", "bypass"),
        verification="pass" if verification.passed else "fail",
        status=200,
        latency_seconds=time.perf_counter() - started_at,
        cost_usd=cost,
        prompt_tokens=outcome.total_usage.prompt_tokens,
        completion_tokens=outcome.total_usage.completion_tokens,
        escalated=outcome.escalated,
        attempts=[(a.tier, a.verdict) for a in outcome.attempts],
        failure_codes=list(verification.failures),
    )
    root_span.set_attribute("cascadegate.final_tier", outcome.final_tier)
    root_span.set_attribute("cascadegate.escalated", outcome.escalated)
    root_span.set_attribute("cascadegate.attempts", len(outcome.attempts))
    root_span.set_attribute("cascadegate.cost_usd", float(cost))
    root_ctx.__exit__(None, None, None)

    return ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4().hex}",
        created=int(time.time()),
        model=result.model,
        choices=[
            Choice(
                index=0,
                message=ChatMessage(role="assistant", content=result.text),
                finish_reason=result.finish_reason,
            )
        ],
        usage=Usage(
            prompt_tokens=outcome.total_usage.prompt_tokens,
            completion_tokens=outcome.total_usage.completion_tokens,
            total_tokens=outcome.total_usage.total_tokens,
        ),
    )
