from pathlib import Path

from streamlit.testing.v1 import AppTest

from support import GOOD_JSON, FakeProvider, RaisingProvider

APP = Path(__file__).resolve().parents[1] / "app.py"


def test_search_shows_interpretation_and_filter(synthetic_run, monkeypatch):
    monkeypatch.setattr(
        "rarezas.llm.registry.make_provider",
        lambda cfg, p=None, m=None: FakeProvider([GOOD_JSON]),
    )
    at = AppTest.from_file(APP, default_timeout=30)
    at.session_state["run_root"] = str(synthetic_run.root)
    at.run()
    at.text_input[0].set_value("las 5 más raras").run()
    assert "Interpretado como" in " ".join(m.value for m in at.markdown)
    assert not at.exception


def test_llm_down_is_a_message_not_a_traceback(synthetic_run, monkeypatch):
    monkeypatch.setattr(
        "rarezas.llm.registry.make_provider",
        lambda cfg, p=None, m=None: RaisingProvider(),
    )
    at = AppTest.from_file(APP, default_timeout=30)
    at.session_state["run_root"] = str(synthetic_run.root)
    at.run()
    at.text_input[0].set_value("x").run()
    assert not at.exception
    assert any("no se pudo conectar" in e.value for e in at.error)


def test_model_choice_changes_provider(synthetic_run, monkeypatch):
    seen = []

    def fake(cfg, p=None, m=None):
        seen.append((p, m))
        return FakeProvider([GOOD_JSON])

    monkeypatch.setattr("rarezas.llm.registry.make_provider", fake)
    at = AppTest.from_file(APP, default_timeout=30)
    at.session_state["run_root"] = str(synthetic_run.root)
    at.run()
    at.selectbox(key="provider").set_value("opencode").run()
    at.selectbox(key="model").set_value("github-copilot/claude-sonnet-5").run()
    at.text_input[0].set_value("x").run()
    assert seen[-1] == ("opencode", "github-copilot/claude-sonnet-5")
