import json

import pytest

from rarezas.llm.base import ProviderError, extract_json
from rarezas.llm.registry import record_call
from support import FakeProvider, RaisingProvider


@pytest.mark.parametrize(
    "text",
    [
        '{"order_by":"score","limit":20}',
        '```json\n{"order_by":"score","limit":20}\n```',
        'Claro, aquí está:\n{"order_by":"score","limit":20}\nEspero que sirva.',
        '{"order_by":"score","limit":20,"region":{"x":[0,0.5],"y":[0,1]}}',
    ],
)
def test_extract_json_tolerates_wrapping(text):
    assert extract_json(text)["limit"] == 20


def test_extract_json_raises_without_json():
    with pytest.raises(ProviderError):
        extract_json("No puedo ayudarte con eso.")


def test_raising_provider_is_a_provider_error():
    with pytest.raises(ProviderError, match="no se pudo conectar"):
        RaisingProvider().generate_structured("s", "u", {})


def test_calls_are_logged(tmp_path):
    provider = FakeProvider(["hola"])
    provider.generate_text("s", "u", 80)
    record_call(tmp_path, provider="fake", model="m", kind="text", latency_s=0.1, ok=True)
    row = json.loads((next(tmp_path.glob("*.jsonl"))).read_text().splitlines()[0])
    assert row["provider"] == "fake" and row["ok"] is True
    assert {"ts", "provider", "model", "kind", "latency_s", "ok", "error", "payload_sha256"} <= set(row)
