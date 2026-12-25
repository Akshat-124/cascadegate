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

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from app import __version__
from app.accounting import UsageLedger
from app.cascade import Cascade
from app.config import Settings
from app.errors import http_exception_handler, validation_exception_handler
from app.http_provider import OpenAICompatibleProvider
from app.middleware import RequestContextMiddleware
from app.policy import load_policy
from app.providers import (
    MockProvider,
    Provider,
    ProviderError,
    ProviderMessage,
    ProviderRefusalError,
    ProviderTimeoutError,
)
from app.router import RulesRouter
from app.schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    Choice,
    Usage,
)

settings = Settings.from_env()
# Fail fast: an invalid routing policy must stop startup, never route traffic.
policy = load_policy(settings.policy_path)
router = RulesRouter(policy)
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
cascade = Cascade(providers=providers, policy=policy, ledger=ledger)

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

    messages = [
        ProviderMessage(role=message.role, content=message.content)
        for message in payload.messages
    ]
    decision = router.decide(
        messages, task_hint=request.headers.get("X-Task-Type")
    )
    # Every response explains its route in headers; reasons never contain
    # prompt text.
    response.headers["X-Route-Tier"] = decision.tier
    response.headers["X-Route-Model"] = decision.model
    response.headers["X-Route-Reason"] = decision.reason

    try:
        outcome = await cascade.run(
            decision=decision,
            messages=messages,
            temperature=payload.temperature,
            max_tokens=payload.max_tokens,
            request_id=getattr(request.state, "request_id", None),
        )
    except ProviderTimeoutError as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except ProviderRefusalError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ProviderError as exc:
        # Typed provider failure; clients get the clean message, never a trace.
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    result = outcome.result

    tenant = (request.headers.get("X-Tenant-Id") or "default")[:64]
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
