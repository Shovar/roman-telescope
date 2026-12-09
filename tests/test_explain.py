import json

import pytest

from rarezas.config import load_config
from rarezas.llm.base import ExplainError
from rarezas.llm.explain import build_payload, explain, unsupported_numbers
from rarezas.tables import read_parquet
from support import GOOD_TEXT, FakeProvider


@pytest.fixture(autouse=True)
def _fresh_explanation_cache(request):
    if "synthetic_run" in request.fixturenames:
        run = request.getfixturevalue("synthetic_run")
        if run.explanations.exists():
            run.explanations.unlink()


def test_payload_contains_only_ficha_data(row_fixture, objects_fixture):
    p = build_payload(row_fixture, objects_fixture)
    assert set(p) == {
        "oid",
        "score",
        "s_lof",
        "s_iso",
        "s_morph",
        "morph_deviation",
        "neighbors",
        "flags",
        "area",
        "ellipticity",
        "color",
    }
    assert len(p["neighbors"]) == 3 and len(p["morph_deviation"]) == 2
    assert "image" not in json.dumps(p).lower()


def test_unsupported_numbers_detects_invention(row_fixture, objects_fixture):
    p = build_payload(row_fixture, objects_fixture)
    assert unsupported_numbers("Su puntuación es 0,97 y su A es 0,72.", p) == []
    assert unsupported_numbers("Tiene 17 brazos espirales.", p) == ["17"]
    assert unsupported_numbers("Score 1,00 y un 99,99 %.", {"score": 0.99993}) == []


def test_hallucinated_number_retries_then_fails(synthetic_run, tmp_path):
    provider = FakeProvider(["Tiene 3 núcleos y 0,97 de rareza."] * 2)
    with pytest.raises(ExplainError, match="no se pudo generar"):
        explain(0, synthetic_run, provider, load_config(), tmp_path)
    assert provider.calls == 2


def test_good_explanation_is_cached(synthetic_run, tmp_path):
    provider = FakeProvider([GOOD_TEXT])
    first = explain(0, synthetic_run, provider, load_config(), tmp_path)
    second = explain(0, synthetic_run, provider, load_config(), tmp_path)
    assert first == second and provider.calls == 1
    df = read_parquet(synthetic_run.explanations)
    assert df.iloc[0].provider == provider.name
    assert len(df.iloc[0].input_hash) == 64


def test_word_limit_retries_once(synthetic_run, tmp_path):
    provider = FakeProvider(["palabra " * 200, GOOD_TEXT])
    text = explain(0, synthetic_run, provider, load_config(), tmp_path)
    assert len(text.split()) <= 80
    assert provider.calls == 2
