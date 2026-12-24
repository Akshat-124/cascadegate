"""OpenAI-compatible HTTP provider adapter.

One adapter unlocks OpenAI, Groq, OpenRouter, Ollama, vLLM — anything
that speaks the OpenAI chat-completions API. Which endpoint and model to
use comes from the routing policy (#3); the API key comes from the
environment variable the policy names. Switching providers is a config
change, never a code change.

Provider failures surface as typed internal errors (`ProviderError`
subclasses), never raw stack traces or upstream bodies to clients.
Prompts are never logged here.
"""

from __future__ import annotations

import os
import time
from collections.abc import Mapping

import httpx

from app.policy import TierConfig
from app.providers import (
    CompletionRequest,
    CompletionResult,
    ProviderClientError,
    ProviderRefusalError,
    ProviderServerError,
    ProviderTimeoutError,
    TokenUsage,
)


class OpenAICompatibleProvider:
    """Provider protocol implementation over httpx."""

    def __init__(
        self,
        *,
        name: str,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout_seconds: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._api_key = api_key
        self._timeout = httpx.Timeout(timeout_seconds)
        self._transport = transport

    @classmethod
    def from_tier(
        cls,
        tier: TierConfig,
        environ: Mapping[str, str] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> OpenAICompatibleProvider:
        """Build from a policy tier; the key is read from the named env var."""
        env = os.environ if environ is None else environ
        api_key = env.get(tier.provider.api_key_env) if tier.provider.api_key_env else None
        return cls(
            name=tier.provider.name,
            base_url=str(tier.provider.base_url),
            model=tier.model,
            api_key=api_key,
            timeout_seconds=tier.provider.timeout_seconds,
            transport=transport,
        )

    async def complete(self, request: CompletionRequest) -> CompletionResult:
        payload: dict = {
            "model": self.model,
            "messages": [
                {"role": message.role, "content": message.content}
                for message in request.messages
            ],
        }
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens

        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        if request.request_id:
            headers["X-Request-Id"] = request.request_id

        started = time.perf_counter()
        try:
            async with httpx.AsyncClient(
                timeout=self._timeout, transport=self._transport, trust_env=False
            ) as client:
                response = await client.post(
                    f"{self.base_url}/chat/completions",
                    json=payload,
                    headers=headers,
                )
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(
                f"{self.name} timed out after {self._timeout.read}s"
            ) from exc
        except httpx.TransportError as exc:
            raise ProviderServerError(
                f"{self.name} unreachable: {type(exc).__name__}", status_code=503
            ) from exc
        latency_ms = (time.perf_counter() - started) * 1000

        if response.status_code >= 400:
            raise self._map_error(response)
        return self._parse_result(response, latency_ms)

    def _map_error(self, response: httpx.Response) -> Exception:
        message = self._upstream_error_message(response)
        status = response.status_code
        lowered = message.lower()
        if "refus" in lowered or "content policy" in lowered or "content_filter" in lowered:
            return ProviderRefusalError(f"{self.name} refused the request")
        if status == 429 or status >= 500:
            return ProviderServerError(
                f"{self.name} returned {status}: {message}", status_code=status
            )
        return ProviderClientError(
            f"{self.name} returned {status}: {message}", status_code=status
        )

    @staticmethod
    def _upstream_error_message(response: httpx.Response) -> str:
        try:
            body = response.json()
            message = body.get("error", {}).get("message", "")
        except ValueError:
            message = ""
        # Truncated upstream message only — never the prompt, never the body.
        return str(message)[:200] or response.reason_phrase or "unknown error"

    def _parse_result(self, response: httpx.Response, latency_ms: float) -> CompletionResult:
        try:
            body = response.json()
            choice = body["choices"][0]
            message = choice["message"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise ProviderServerError(
                f"{self.name} returned a malformed response", status_code=502
            ) from exc

        if message.get("refusal"):
            raise ProviderRefusalError(f"{self.name} refused the request")
        text = message.get("content") or ""
        usage = body.get("usage") or {}
        return CompletionResult(
            text=text,
            model=body.get("model") or self.model,
            provider=self.name,
            usage=TokenUsage(
                prompt_tokens=int(usage.get("prompt_tokens", 0)),
                completion_tokens=int(usage.get("completion_tokens", 0)),
            ),
            latency_ms=latency_ms,
            finish_reason=choice.get("finish_reason") or "stop",
        )
