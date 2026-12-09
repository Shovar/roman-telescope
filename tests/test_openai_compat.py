import json

import httpx
import pytest

from rarezas.llm.base import ProviderError
from rarezas.llm.openai_compat import OpenAICompatProvider

# Representative stand-in for the filter schema that Task 17 ships in
# rarezas.llm.schema.  Task 16 only forwards whatever schema it is given.
FILTER_SCHEMA = {
    "type": "object",
    "properties": {
        "order_by": {"type": "string", "enum": ["score", "ellipticity", "area"]},
        "limit": {"type": "integer", "minimum": 1, "maximum": 200},
    },
    "required": ["order_by", "limit"],
    "additionalProperties": False,
}


def test_openai_compat_payload_and_errors(httpx_mock):
    httpx_mock.add_response(json={"choices": [{"message": {"content": '{"ok":true}'}}]})
    provider = OpenAICompatProvider(base_url="http://x/v1", model="llama3.2:3b", timeout_s=5)
    assert provider.generate_structured("s", "u", FILTER_SCHEMA) == {"ok": True}
    sent = json.loads(httpx_mock.get_requests()[0].content)
    assert sent["model"] == "llama3.2:3b" and sent["temperature"] == 0
    assert sent["response_format"]["json_schema"]["schema"] == FILTER_SCHEMA


def test_openai_compat_falls_back_to_json_object(httpx_mock):
    httpx_mock.add_response(status_code=400, json={"error": "json_schema unsupported"})
    httpx_mock.add_response(json={"choices": [{"message": {"content": '{"ok":true}'}}]})
    provider = OpenAICompatProvider("http://x/v1", "m", 5)
    assert provider.generate_structured("s", "u", FILTER_SCHEMA) == {"ok": True}
    requests = httpx_mock.get_requests()
    assert len(requests) == 2
    assert json.loads(requests[1].content)["response_format"] == {"type": "json_object"}


def test_openai_compat_connection_error_is_provider_error(httpx_mock):
    httpx_mock.add_exception(httpx.ConnectError("down"))
    with pytest.raises(ProviderError, match="no se pudo conectar"):
        OpenAICompatProvider("http://x/v1", "m", 1).generate_text("s", "u", 80)


def test_openai_compat_http_error_is_provider_error(httpx_mock):
    httpx_mock.add_response(status_code=500, text="boom")
    with pytest.raises(ProviderError, match="HTTP 500"):
        OpenAICompatProvider("http://x/v1", "m", 5).generate_text("s", "u", 80)


def test_generate_text_truncates_to_max_words(httpx_mock):
    long_text = " ".join(f"palabra{i}" for i in range(120))
    httpx_mock.add_response(json={"choices": [{"message": {"content": long_text}}]})
    out = OpenAICompatProvider("http://x/v1", "m", 5).generate_text("s", "u", 80)
    assert len(out.split()) == 80
    assert "response_format" not in json.loads(httpx_mock.get_requests()[0].content)


def test_missing_api_key_env_is_explicit(monkeypatch):
    monkeypatch.delenv("MY_KEY", raising=False)
    provider = OpenAICompatProvider("http://x/v1", "m", 5, api_key_env="MY_KEY")
    with pytest.raises(ProviderError, match="MY_KEY"):
        provider.generate_text("s", "u", 80)


def test_api_key_is_sent_as_bearer(httpx_mock, monkeypatch):
    monkeypatch.setenv("MY_KEY", "secreto")
    httpx_mock.add_response(json={"choices": [{"message": {"content": "hola"}}]})
    OpenAICompatProvider("http://x/v1", "m", 5, api_key_env="MY_KEY").generate_text("s", "u", 80)
    assert httpx_mock.get_requests()[0].headers["authorization"] == "Bearer secreto"
