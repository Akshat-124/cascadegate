import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.providers import (
    CompletionRequest,
    MockBehavior,
    MockProvider,
    Provider,
    ProviderMessage,
    ProviderRefusalError,
    ProviderServerError,
    ProviderTimeoutError,
)

client = TestClient(app)


def _request(text: str = "Say hello") -> CompletionRequest:
    return CompletionRequest(
        model="cascadegate/auto",
        messages=[ProviderMessage(role="user", content=text)],
    )


def test_mock_satisfies_provider_protocol() -> None:
    assert isinstance(MockProvider(), Provider)


def test_mock_success_is_deterministic_with_usage_and_latency() -> None:
    provider = MockProvider()
    first = asyncio.run(provider.complete(_request()))
    second = asyncio.run(provider.complete(_request()))
    assert first.text == second.text == "Mock response to: Say hello"
    assert first.provider == "mock"
    assert first.usage.prompt_tokens == 2
    assert first.usage.completion_tokens > 0
    assert first.usage.total_tokens == (
        first.usage.prompt_tokens + first.usage.completion_tokens
    )
    assert first.latency_ms > 0
    assert len(provider.calls) == 2


def test_mock_scripted_text_and_latency() -> None:
    provider = MockProvider(
        script=[MockBehavior(text="scripted answer", latency_ms=123.0)]
    )
    result = asyncio.run(provider.complete(_request()))
    assert result.text == "scripted answer"
    assert result.latency_ms == 123.0


def test_mock_timeout_failure_mode() -> None:
    provider = MockProvider(script=[MockBehavior(kind="timeout")])
    with pytest.raises(ProviderTimeoutError):
        asyncio.run(provider.complete(_request()))


def test_mock_server_error_failure_mode() -> None:
    provider = MockProvider(
        script=[MockBehavior(kind="server_error", status_code=503)]
    )
    with pytest.raises(ProviderServerError) as excinfo:
        asyncio.run(provider.complete(_request()))
    assert excinfo.value.status_code == 503


def test_mock_malformed_json_failure_mode() -> None:
    provider = MockProvider(script=[MockBehavior(kind="malformed_json")])
    result = asyncio.run(provider.complete(_request()))
    with pytest.raises(json.JSONDecodeError):
        json.loads(result.text)


def test_mock_refusal_failure_mode() -> None:
    provider = MockProvider(script=[MockBehavior(kind="refusal")])
    with pytest.raises(ProviderRefusalError):
        asyncio.run(provider.complete(_request()))


def test_gateway_round_trip_uses_only_mock_provider() -> None:
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "cascadegate/auto",
            "messages": [{"role": "user", "content": "ping"}],
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["model"] == "mock-model"
    assert body["choices"][0]["message"]["content"] == "Mock response to: ping"
    assert body["usage"]["total_tokens"] > 0
    assert response.headers["X-Request-Id"]
