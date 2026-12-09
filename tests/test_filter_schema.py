import pytest

from rarezas.llm.base import FilterError
from rarezas.llm.execute import execute
from rarezas.llm.schema import describe, parse_filter
from support import VOCAB


def test_unknown_field_never_reaches_execution():
    with pytest.raises(FilterError, match="order_by"):
        parse_filter({"sort_by": "score", "limit": 10}, VOCAB)


def test_vocab_is_resolved_and_accent_insensitive():
    f = parse_filter(
        {"ellipticity_min": "vocab:alargada", "A_min": "vocab:asimetrica"}, VOCAB
    )
    assert f["ellipticity_min"] == 0.45 and f["A_min"] == 0.60
    assert parse_filter({"ellipticity_min": "vocab:ALARGÁDA"}, VOCAB)[
        "ellipticity_min"
    ] == 0.45
    with pytest.raises(FilterError):
        parse_filter({"A_min": "vocab:alargada"}, VOCAB)  # la palabra no define A


def test_bounds_range_and_clarify():
    for bad in (
        {"limit": 0},
        {"score_min": 1.5},
        {"ellipticity_min": 0.8, "ellipticity_max": 0.2},
        {"region": {"x": [0.9, 0.1], "y": [0, 1]}},
        {"color": "verde"},
    ):
        with pytest.raises(FilterError):
            parse_filter(bad, VOCAB)
    assert parse_filter({"clarify": "¿Qué entiendes por raro?"}, VOCAB)["clarify"]


def test_execute_filters_and_orders(objects_fixture, embeddings_fixture, cfg_fixture):
    out = execute(
        {"order_by": "score", "limit": 3}, objects_fixture, embeddings_fixture, cfg_fixture
    )
    assert len(out) == 3 and out.score.is_monotonic_decreasing
    out = execute(
        {"region": {"x": [0, 0.5], "y": [0, 1]}, "limit": 100},
        objects_fixture,
        embeddings_fixture,
        cfg_fixture,
    )
    assert (out.x < cfg_fixture["image"]["width"] / 2 + 1).all()


def test_similar_to_recomputes_beyond_stored_neighbors(
    objects_fixture, embeddings_fixture, cfg_fixture
):
    out = execute(
        {"similar_to": int(objects_fixture.oid.iloc[0]), "limit": 20},
        objects_fixture,
        embeddings_fixture,
        cfg_fixture,
    )
    assert len(out) == 20 and int(objects_fixture.oid.iloc[0]) not in set(out.oid)


def test_describe_is_deterministic():
    f = parse_filter(
        {"order_by": "score", "limit": 20, "ellipticity_min": "vocab:alargada"}, VOCAB
    )
    assert describe(f) == "las 20 más raras con elipticidad ≥ 0,45"
