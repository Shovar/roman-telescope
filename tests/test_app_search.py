from pathlib import Path
from types import SimpleNamespace

from streamlit.testing.v1 import AppTest

from rarezas.llm.base import ProviderError

APP = Path(__file__).resolve().parents[1] / "app.py"


def _result(rows, *, clarify=None):
    return SimpleNamespace(rows=rows, clarify=clarify, interpreted="objetos alargados", filt={})


def test_search_runs_on_submit_and_not_sidebar_rerun(synthetic_run, monkeypatch):
    calls = []
    monkeypatch.setattr("rarezas.llm.registry.make_provider", lambda *args: object())

    def fake_answer(query, provider, objects, embeddings, vocab, cfg, results):
        calls.append((query, cfg["image"]["width"]))
        return _result(objects.head(3))

    monkeypatch.setattr("rarezas.llm.query.answer", fake_answer)
    at = AppTest.from_file(APP, default_timeout=30)
    at.session_state["run_root"] = str(synthetic_run.root)
    at.run()
    at.text_input[0].set_value("objetos alargados")
    assert calls == []
    at.form_submit_button[0].click().run()
    assert len(calls) == 1 and calls[0][1] > 0
    assert any("Interpretado como" in item.value for item in at.markdown)
    oid = int(at.session_state["search_result"].rows.iloc[0]["oid"])
    at.button(key=f"object_{oid}").click().run()
    assert len(calls) == 1
    at.form_submit_button[0].click().run()
    assert len(calls) == 2
    assert not at.exception


def test_search_shows_only_matching_objects_and_measurements(synthetic_run, monkeypatch):
    monkeypatch.setattr("rarezas.llm.registry.make_provider", lambda *args: object())
    monkeypatch.setattr(
        "rarezas.llm.query.answer",
        lambda query, provider, objects, *args: _result(objects.head(2)),
    )
    at = AppTest.from_file(APP, default_timeout=30)
    at.session_state["run_root"] = str(synthetic_run.root)
    at.run()
    at.text_input[0].set_value("objetos alargados")
    at.form_submit_button[0].click().run()
    assert any("Objetos mostrados: 2 de 2" in item.value for item in at.subheader)
    assert len([item for item in at.caption if "Elipticidad" in item.value]) == 2
    assert not at.exception


def test_empty_search_results_show_recovery_message(synthetic_run, monkeypatch):
    monkeypatch.setattr("rarezas.llm.registry.make_provider", lambda *args: object())
    monkeypatch.setattr(
        "rarezas.llm.query.answer",
        lambda query, provider, objects, *args: _result(objects.iloc[0:0]),
    )
    at = AppTest.from_file(APP, default_timeout=30)
    at.session_state["run_root"] = str(synthetic_run.root)
    at.run()
    at.text_input[0].set_value("ningún objeto")
    at.form_submit_button[0].click().run()
    assert any("No hay objetos" in item.value for item in at.info)


def test_search_reports_model_error(synthetic_run, monkeypatch):
    def fail(*args):
        raise ProviderError("no se pudo conectar")

    monkeypatch.setattr("rarezas.llm.registry.make_provider", fail)
    at = AppTest.from_file(APP, default_timeout=30)
    at.session_state["run_root"] = str(synthetic_run.root)
    at.run()
    at.text_input[0].set_value("objeto")
    at.form_submit_button[0].click().run()
    assert any("no se pudo conectar" in item.value for item in at.error)
    assert not at.exception


def test_unclear_search_does_not_show_unfiltered_objects(synthetic_run, monkeypatch):
    monkeypatch.setattr("rarezas.llm.registry.make_provider", lambda *args: object())
    monkeypatch.setattr(
        "rarezas.llm.query.answer",
        lambda query, provider, objects, *args: _result(
            objects.iloc[0:0], clarify="¿Qué forma buscas?"
        ),
    )
    at = AppTest.from_file(APP, default_timeout=30)
    at.session_state["run_root"] = str(synthetic_run.root)
    at.run()
    at.text_input[0].set_value("algo")
    at.form_submit_button[0].click().run()
    assert any("¿Qué forma buscas?" in item.value for item in at.info)
    assert not [item for item in at.button if item.key and item.key.startswith("object_")]


def test_search_defaults_to_configured_text_model(synthetic_run, monkeypatch):
    from app import _models

    _models.clear()
    monkeypatch.setattr(
        "rarezas.llm.catalog.list_models",
        lambda provider, cfg: ["nomic-embed-text:latest", "llama3.2:3b"],
    )
    at = AppTest.from_file(APP, default_timeout=30)
    at.session_state["run_root"] = str(synthetic_run.root)
    at.run()
    assert at.selectbox(key="model").value == "llama3.2:3b"


def test_search_uses_selected_provider_and_model(synthetic_run, monkeypatch):
    from app import _models

    _models.clear()
    seen = []
    monkeypatch.setattr(
        "rarezas.llm.catalog.list_models",
        lambda provider, cfg: (
            ["github-copilot/claude-sonnet-5"] if provider == "opencode" else []
        ),
    )

    def provider(cfg, name, model):
        seen.append((name, model))
        return object()

    monkeypatch.setattr("rarezas.llm.registry.make_provider", provider)
    monkeypatch.setattr(
        "rarezas.llm.query.answer",
        lambda query, provider, objects, *args: _result(objects.head(1)),
    )
    at = AppTest.from_file(APP, default_timeout=30)
    at.session_state["run_root"] = str(synthetic_run.root)
    at.run()
    at.selectbox(key="provider").set_value("opencode").run()
    at.selectbox(key="model").set_value("github-copilot/claude-sonnet-5").run()
    at.text_input[0].set_value("alargadas")
    at.form_submit_button[0].click().run()
    assert seen == [("opencode", "github-copilot/claude-sonnet-5")]
    assert not at.exception
