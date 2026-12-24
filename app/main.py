"""CascadeGate API entrypoint.

OpenAI-compatible `POST /v1/chat/completions` surface with request IDs,
structured logging, and the standard error envelope. Requests round-trip
through the deterministic mock provider by default, or the
OpenAI-compatible HTTP adapter with PROVIDER_MODE=http; the rules router
(#6) and cascade (#9) take over tier selection in later issues. Mock
answers are labelled as mock output, never presented as real responses.
"""

from __future__ import annotations

import time
import uuid

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from app import __version__
from app.config import Settings
from app.errors import http_exception_handler, validation_exception_handler
from app.http_provider import OpenAICompatibleProvider
from app.middleware import RequestContextMiddleware
from app.policy import load_policy
from app.providers import (
    CompletionRequest,
    MockProvider,
    Provider,
    ProviderError,
    ProviderMessage,
    ProviderRefusalError,
    ProviderTimeoutError,
)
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
# PROVIDER_MODE=mock (default) serves deterministically and free;
# PROVIDER_MODE=http serves through the policy's default tier via the
# OpenAI-compatible adapter. The router (#6) picks tiers per request later.
if settings.provider_mode == "http":
    provider: Provider = OpenAICompatibleProvider.from_tier(
        policy.tier(policy.routing.default_tier)
    )
elif settings.provider_mode == "mock":
    provider = MockProvider()
else:
    raise RuntimeError(
        f"Unknown PROVIDER_MODE '{settings.provider_mode}'; expected 'mock' or 'http'"
    )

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


@app.post(
    "/v1/chat/completions",
    response_model=ChatCompletionResponse,
    tags=["chat"],
)
async def create_chat_completion(
    payload: ChatCompletionRequest, request: Request
) -> ChatCompletionResponse:
    if payload.stream:
        raise HTTPException(
            status_code=400,
            detail="Streaming is not supported yet; send stream=false.",
        )

    try:
        result = await provider.complete(
            CompletionRequest(
                model=payload.model,
                messages=[
                    ProviderMessage(role=message.role, content=message.content)
                    for message in payload.messages
                ],
                temperature=payload.temperature,
                max_tokens=payload.max_tokens,
                request_id=getattr(request.state, "request_id", None),
            )
        )
    except ProviderTimeoutError as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except ProviderRefusalError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ProviderError as exc:
        # Typed provider failure; clients get the clean message, never a trace.
        raise HTTPException(status_code=502, detail=str(exc)) from exc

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
            prompt_tokens=result.usage.prompt_tokens,
            completion_tokens=result.usage.completion_tokens,
            total_tokens=result.usage.total_tokens,
        ),
    )
