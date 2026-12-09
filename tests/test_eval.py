import json
from collections import Counter
from pathlib import Path

from rarezas.cli import main
from rarezas.config import load_config
from rarezas.eval import eval_queries, load_queries, matches, planned_calls
from rarezas.tables import read_objects
from support import ScriptedEvalProvider

CFG = load_config()
CORPUS = Path("config/queries.yaml")


def test_corpus_shape_and_coverage():
    qs = load_queries(CORPUS, top_oid=42)
    assert len(qs) == 20
    kinds = Counter(q["kind"] for q in qs)
    assert kinds["clarify"] == 2 and kinds["similar_to"] == 2 and kinds["vocab"] == 4
    assert all(q["text"] and q["expected"] for q in qs)
    assert all("{{top_oid}}" not in q["text"] for q in qs)
    assert all(q["expected"].get("similar_to") == 42 for q in qs if q["kind"] == "similar_to")


def test_canonical_rules():
    assert matches(
        {"score_min": 0.5, "order_by": "score", "limit": 10},
        {"limit": 10, "order_by": "score", "score_min": 0.5000000001},
    )
    assert not matches(
        {"order_by": "score", "limit": 10},
        {"order_by": "score", "limit": 10, "score_min": 0.5},
    )
    assert matches({"clarify": True}, {"clarify": "¿Cuál de las dos?"})
    assert matches(
        {"order_by": "score", "limit": 5, "ellipticity_min": "vocab:alargada"},
        {"order_by": "score", "limit": 5, "ellipticity_min": 0.45},
    )


def test_eval_reports_all_queries(run_fixture, tmp_path):
    provider = ScriptedEvalProvider()
    rep = eval_queries(run_fixture, provider, CFG, tmp_path)
    assert rep["total"] == 20 and 0 <= rep["correct"] <= 20
    lines = next(tmp_path.glob("*.jsonl")).read_text().splitlines()
    assert len(lines) == 20
    first = json.loads(lines[0])
    assert {
        "query",
        "expected",
        "got",
        "ok",
        "latency_s",
        "provider",
        "model",
    } <= set(first)


def test_scripted_provider_matches_the_corpus(run_fixture, tmp_path):
    objects = read_objects(run_fixture)
    top_oid = int(objects.loc[objects["score"].idxmax(), "oid"])
    queries = load_queries(CORPUS, top_oid=top_oid)
    provider = ScriptedEvalProvider(queries)
    rep = eval_queries(
        run_fixture, provider, CFG, tmp_path, queries=queries
    )
    assert rep["correct"] == rep["total"] == 20


def test_announces_call_count_before_running(capsys, run_fixture, tmp_path):
    assert planned_calls(load_queries(CORPUS, top_oid=1)) == 40
    assert (
        main(
            [
                "eval",
                "--run",
                str(run_fixture.root),
                "--dry-run",
                "--results-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    assert "40 llamadas" in capsys.readouterr().out
    assert not list(tmp_path.glob("*.jsonl"))
