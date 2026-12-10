import json

import pytest

from rarezas.llm.base import QueryError
from rarezas.llm.query import answer
from support import VOCAB, FakeProvider


def test_invalid_then_valid_retries_once(
    objects_fixture, embeddings_fixture, cfg_fixture, tmp_path
):
    provider = FakeProvider(
        ['{"sort_by":"score"}', '{"order_by":"score","limit":5}']
    )
    res = answer(
        "the 5 objects with the highest confidence",
        provider,
        objects_fixture,
        embeddings_fixture,
        VOCAB,
        cfg_fixture,
        tmp_path,
    )
    assert res.attempts == 2 and len(res.rows) == 5
    assert provider.calls == 2
    assert res.interpreted == "the 5 objects with the highest primary confidence"


def test_two_failures_raise_query_error(
    objects_fixture, embeddings_fixture, cfg_fixture, tmp_path
):
    provider = FakeProvider(['{"sort_by":"score"}', '{"nope":1}'])
    with pytest.raises(QueryError, match="could not interpret"):
        answer(
            "x",
            provider,
            objects_fixture,
            embeddings_fixture,
            VOCAB,
            cfg_fixture,
            tmp_path,
        )


def test_clarify_does_not_execute(
    objects_fixture, embeddings_fixture, cfg_fixture, tmp_path, monkeypatch
):
    def boom(*args, **kwargs):
        raise AssertionError("execute no debe llamarse")

    monkeypatch.setattr("rarezas.llm.query.execute", boom)
    provider = FakeProvider(['{"clarify":"¿Qué característica quieres buscar?"}'])
    res = answer(
        "busca algo",
        provider,
        objects_fixture,
        embeddings_fixture,
        VOCAB,
        cfg_fixture,
        tmp_path,
    )
    assert res.clarify and len(res.rows) == 0
    assert res.attempts == 1


def test_clarify_is_retried_when_the_query_has_a_concrete_cue(
    objects_fixture, embeddings_fixture, cfg_fixture, tmp_path
):
    provider = FakeProvider(
        [
            '{"clarify":"¿Qué color?"}',
            '{"order_by":"score","limit":5,"color":"rojo"}',
        ]
    )
    res = answer(
        "red objects",
        provider,
        objects_fixture,
        embeddings_fixture,
        VOCAB,
        cfg_fixture,
        tmp_path,
    )
    assert res.attempts == 2
    assert res.filt == {"order_by": "score", "limit": 5, "color": "rojo"}
    assert len(res.rows) == 5


def test_rule_fallback_after_two_bad_attempts(
    objects_fixture, embeddings_fixture, cfg_fixture, tmp_path
):
    provider = FakeProvider(['{"nope":1}', '{"sort_by":"score"}'])
    res = answer(
        "red objects",
        provider,
        objects_fixture,
        embeddings_fixture,
        VOCAB,
        cfg_fixture,
        tmp_path,
    )
    assert res.source == "reglas"
    assert res.filt == {"color": "rojo", "order_by": "score"}
    assert len(res.rows) and (res.rows["color_index"] > 0.05).all()
    assert provider.calls == 2


def test_every_attempt_is_logged(
    objects_fixture, embeddings_fixture, cfg_fixture, tmp_path
):
    provider = FakeProvider(
        ['{"sort_by":"score"}', '{"order_by":"score","limit":5}']
    )
    answer(
        "x",
        provider,
        objects_fixture,
        embeddings_fixture,
        VOCAB,
        cfg_fixture,
        tmp_path,
    )
    rows = [
        json.loads(line)
        for line in next(tmp_path.glob("*.jsonl")).read_text().splitlines()
    ]
    assert len(rows) == 2 and rows[0]["ok"] is False
    assert rows[1]["ok"] is True and rows[0]["error"]
    assert {row["kind"] for row in rows} == {"query"}
