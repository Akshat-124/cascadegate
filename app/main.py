"""CascadeGate API entrypoint.

Issue #2 scope: the OpenAI-compatible `POST /v1/chat/completions` surface
with request IDs, structured logging, and the standard error envelope.
Routing policy (#3), provider adapters (#4/#5), and the cascade (#9) plug
into this endpoint in later issues; until then it answers with a clearly
labelled stub completion so SDK clients can integrate against the contract.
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
from app.middleware import RequestContextMiddleware
from app.policy import load_policy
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


def _estimate_tokens(text: str) -> int:
    """Rough whitespace token estimate until real provider usage lands (#5/#7)."""
    return max(1, len(text.split()))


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
def create_chat_completion(
    payload: ChatCompletionRequest, request: Request
) -> ChatCompletionResponse:
    if payload.stream:
        raise HTTPException(
            status_code=400,
            detail="Streaming is not supported yet; send stream=false.",
        )

    # Stub completion: provider routing arrives in issues #3-#5 and #9.
    # The response is labelled as a stub so nobody mistakes it for a model answer.
    content = (
        "CascadeGate stub response: the API contract is live, "
        "model routing lands in later issues."
    )
    prompt_tokens = sum(_estimate_tokens(message.content) for message in payload.messages)
    completion_tokens = _estimate_tokens(content)
    return ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4().hex}",
        created=int(time.time()),
        model=payload.model,
        choices=[
            Choice(
                index=0,
                message=ChatMessage(role="assistant", content=content),
                finish_reason="stop",
            )
        ],
        usage=Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )
