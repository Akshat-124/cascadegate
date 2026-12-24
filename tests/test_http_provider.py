import asyncio
import json
import time

import httpx
import pytest

from app.http_provider import OpenAICompatibleProvider
from app.policy import load_policy
from app.providers import (
    CompletionRequest,
    Provider,
    ProviderClientError,
    ProviderMessage,
    ProviderRefusalError,
    ProviderServerError,
    ProviderTimeoutError,
)


def _request() -> CompletionRequest:
    return CompletionRequest(
        model="cascadegate/auto",
        messages=[ProviderMessage(role="user", content="Say hello")],
        temperature=0.2,
        max_tokens=64,
        request_id="req_test",
    )


def _provider(handler, **kwargs) -> OpenAICompatibleProvider:
    return OpenAICompatibleProvider(
        name="test-provider",
        base_url="https://provider.example/v1",
        model="test-model",
        transport=httpx.MockTransport(handler),
        **kwargs,
    )


def test_http_provider_satisfies_protocol_and_parses_usage() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("Authorization")
        seen["request_id"] = request.headers.get("X-Request-Id")
        seen["payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "model": "test-model-2026",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "hello"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 11, "completion_tokens": 7},
            },
        )

    provider = _provider(handler, api_key="secret-test-key")
    assert isinstance(provider, Provider)
    result = asyncio.run(provider.complete(_request()))

    assert result.text == "hello"
    assert result.model == "test-model-2026"
    assert result.provider == "test-provider"
    assert result.usage.prompt_tokens == 11
    assert result.usage.completion_tokens == 7
    assert result.usage.total_tokens == 18
    assert result.latency_ms >= 0
    # Tier model is sent upstream, not the gateway's routing alias.
    assert seen["payload"]["model"] == "test-model"
    assert seen["payload"]["temperature"] == 0.2
    assert seen["url"] == "https://provider.example/v1/chat/completions"
    assert seen["auth"] == "Bearer secret-test-key"
    assert seen["request_id"] == "req_test"


def test_no_api_key_means_no_auth_header_for_local_endpoints() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert "Authorization" not in request.headers
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "local ok"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 2},
            },
        )

    result = asyncio.run(_provider(handler).complete(_request()))
    assert result.text == "local ok"


@pytest.mark.parametrize("status", [429, 500, 503])
def test_retryable_statuses_map_to_server_error(status: int) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"error": {"message": "upstream boom"}})

    with pytest.raises(ProviderServerError) as excinfo:
        asyncio.run(_provider(handler).complete(_request()))
    assert excinfo.value.status_code == status
    assert "Say hello" not in str(excinfo.value)  # prompt never leaks into errors


def test_client_error_maps_to_typed_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": {"message": "model not found"}})

    with pytest.raises(ProviderClientError) as excinfo:
        asyncio.run(_provider(handler).complete(_request()))
    assert excinfo.value.status_code == 404


def test_refusal_field_maps_to_refusal_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": None, "refusal": "no"}}]},
        )

    with pytest.raises(ProviderRefusalError):
        asyncio.run(_provider(handler).complete(_request()))


def test_malformed_upstream_response_maps_to_server_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"unexpected": True})

    with pytest.raises(ProviderServerError, match="malformed"):
        asyncio.run(_provider(handler).complete(_request()))


def test_timeout_is_enforced_against_delayed_server() -> None:
    # A real local server that answers too slowly: the adapter's timeout
    # must fire instead of waiting for the late response.
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class SlowHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            time.sleep(0.5)
            body = json.dumps(
                {"choices": [{"message": {"content": "late"}}]}
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), SlowHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        provider = OpenAICompatibleProvider(
            name="slow-local",
            base_url=f"http://127.0.0.1:{server.server_address[1]}/v1",
            model="slow-model",
            timeout_seconds=0.05,
        )
        with pytest.raises(ProviderTimeoutError):
            asyncio.run(provider.complete(_request()))
    finally:
        server.shutdown()


def test_from_tier_reads_key_from_named_env_var() -> None:
    policy = load_policy()
    frontier = OpenAICompatibleProvider.from_tier(
        policy.tier("frontier"), environ={"OPENAI_API_KEY": "sk-test"}
    )
    assert frontier.name == "openai"
    assert frontier.base_url == "https://api.openai.com/v1"
    assert frontier.model == policy.tier("frontier").model

    # Local Ollama tier needs no key: config-only switch of endpoint + model.
    cheap = OpenAICompatibleProvider.from_tier(policy.tier("cheap"), environ={})
    assert cheap.base_url == "http://localhost:11434/v1"
    assert cheap.model == "llama3.1:8b"
