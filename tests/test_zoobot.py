import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image
from types import SimpleNamespace

def test_probabilities_follow_the_question_tree():
    from rarezas.zoobot import probabilities

    pairs = {
        "shape": ["_smooth", "_disk", "_problem"],
        "edge": ["_yes", "_no"],
        "arms": ["_yes", "_no"],
    }
    dependencies = {"shape": None, "edge": "shape_disk", "arms": "edge_no"}
    concentrations = np.array([[2, 6, 2, 1, 3, 3, 1]], dtype=float)

    result = probabilities(concentrations, pairs, dependencies)

    assert result.loc[0, "shape_disk"] == pytest.approx(0.6)
    assert result.loc[0, "edge_no"] == pytest.approx(0.45)
    assert result.loc[0, "arms_yes"] == pytest.approx(0.3375)
    assert result.loc[0, "score"] == pytest.approx(0.6)
    assert result.loc[0, "morphology"] == "shape_disk"


def test_probabilities_reject_invalid_outputs():
    from rarezas.zoobot import probabilities

    with pytest.raises(ValueError):
        probabilities(np.array([[0, 0]]), {"shape": ["_a", "_b"]}, {"shape": None})


def test_classification_persists_ids_and_predictions_in_object_order(tmp_path):
    from rarezas.tables import read_parquet, write_objects
    from rarezas.zoobot import classify_all

    run = SimpleNamespace(
        root=tmp_path, objects=tmp_path / "objects.parquet",
        cutouts=tmp_path / "cutouts", embeddings=tmp_path / "embeddings.npy",
    )
    run.cutouts.mkdir()
    write_objects(pd.DataFrame({"oid": [17, 3]}), run)
    for oid in (17, 3):
        Image.new("RGB", (10, 10), (oid, 0, 0)).save(run.cutouts / f"{oid}.png")

    class Model:
        questions = {"shape": ["_smooth", "_disk", "_problem"]}
        dependencies = {"shape": None}

        def predict_batch(self, images):
            pixels = [im.getpixel((0, 0))[0] for im in images]
            return np.array([[p, 1, 1] for p in pixels]), np.array([[p, 1] for p in pixels])

    classify_all(run, {"classify": {"batch": 1}}, Model())
    classified = read_parquet(tmp_path / "morphology.parquet")
    assert classified["oid"].tolist() == [17, 3]
    assert classified["shape_smooth"].tolist() == pytest.approx([17 / 19, 3 / 5])
    assert np.load(run.embeddings)[:, 0].tolist() == [17, 3]


def test_pipeline_classifies_and_uses_probability_as_score(tmp_path, synthetic_image, monkeypatch):
    from rarezas.config import load_config, new_run
    from rarezas.pipeline import run_pipeline
    from rarezas.tables import read_objects, write_objects

    cfg = load_config()
    run = new_run(synthetic_image, cfg, run_id="new", runs_dir=tmp_path)
    write_objects(pd.DataFrame({"oid": [7, 11]}), run)
    result = pd.DataFrame({"oid": [11, 7], "score": [0.8, 0.6]})
    def classify(run, cfg):
        result.to_parquet(run.root / "morphology.parquet", index=False)
        np.save(run.embeddings, np.ones((2, 1)))
        return result
    monkeypatch.setattr("rarezas.pipeline.classify_all", classify)

    run_pipeline(synthetic_image, cfg, run_id="new", steps=["classify"], runs_dir=tmp_path)
    scores = read_objects(run).set_index("oid")["score"]
    assert scores.loc[7] == pytest.approx(0.6)
    assert scores.loc[11] == pytest.approx(0.8)


def test_failed_classification_preserves_previous_results(tmp_path, synthetic_image, monkeypatch):
    from rarezas.config import load_config, new_run
    from rarezas.pipeline import run_pipeline
    from rarezas.tables import write_objects

    cfg = load_config()
    run = new_run(synthetic_image, cfg, run_id="retry", runs_dir=tmp_path)
    write_objects(pd.DataFrame({"oid": [1], "score": [0.7]}), run)
    (run.root / "morphology.parquet").write_bytes(b"previous classification")
    run.embeddings.write_bytes(b"previous embeddings")

    def fail(run, cfg):
        raise RuntimeError("model unavailable")

    monkeypatch.setattr("rarezas.pipeline.classify_all", fail)
    with pytest.raises(RuntimeError, match="model unavailable"):
        run_pipeline(synthetic_image, cfg, run_id="retry", steps=["classify"], runs_dir=tmp_path)
    assert (run.root / "morphology.parquet").read_bytes() == b"previous classification"
    assert run.embeddings.read_bytes() == b"previous embeddings"


def test_pipeline_does_not_overwrite_legacy_runs(tmp_path, synthetic_image):
    from rarezas.config import load_config, new_run
    from rarezas.pipeline import PipelineError, run_pipeline

    cfg = load_config()
    run = new_run(synthetic_image, cfg, run_id="legacy", runs_dir=tmp_path)
    saved = yaml.safe_load(run.config.read_text())
    saved.pop("classifier", None)
    run.config.write_text(yaml.safe_dump(saved))
    before = run.config.read_bytes()

    with pytest.raises(PipelineError, match="antigua"):
        run_pipeline(synthetic_image, cfg, run_id="legacy", runs_dir=tmp_path)
    assert run.config.read_bytes() == before
    assert not run.objects.exists()


def test_classification_join_checks_ids_instead_of_position():
    from rarezas.zoobot import join_classification

    objects = pd.DataFrame({"oid": [17, 3], "score": [0.7, 0.8]})
    predictions = pd.DataFrame({"oid": [3, 17], "shape_disk": [0.2, 0.9]})
    joined = join_classification(objects, predictions)
    assert joined["shape_disk"].tolist() == [0.9, 0.2]
    with pytest.raises(ValueError, match="alinead"):
        join_classification(objects, predictions.iloc[:1])
    predictions["score"] = [0.8, 0.1]
    with pytest.raises(ValueError, match="alinead"):
        join_classification(objects, predictions)


def test_query_orders_by_selected_feature_not_by_root_confidence():
    from rarezas.llm.execute import execute
    from rarezas.llm.schema import parse_filter

    objects = pd.DataFrame({
        "oid": [1, 2, 3], "score": [0.9, 0.7, 0.8],
        "has-spiral-arms-euclid_yes": [0.1, 0.8, 0.5],
    })
    filt = parse_filter({
        "feature": "has-spiral-arms-euclid_yes",
        "feature_min": 0.3,
        "order_by": "score",
    }, {})
    assert execute(filt, objects, None, {})["oid"].tolist() == [2, 3]


def test_query_rejects_order_conflicting_with_feature():
    from rarezas.llm.base import FilterError
    from rarezas.llm.schema import parse_filter

    with pytest.raises(FilterError, match="orden"):
        parse_filter({"feature": "has-spiral-arms-euclid_yes", "order_by": "flux"}, {})


def test_app_reads_predictions_and_rejects_runs_without_them(tmp_path, synthetic_image):
    import app
    from rarezas.config import load_config, new_run
    from rarezas.tables import SchemaError, write_objects, write_parquet

    run = new_run(synthetic_image, load_config(), run_id="view", runs_dir=tmp_path)
    write_objects(pd.DataFrame({"oid": [1]}), run)
    with pytest.raises(SchemaError, match="Zoobot"):
        app.load_objects(run)
    write_parquet(pd.DataFrame({
        "oid": [1], "morphology": ["smooth-or-featured-euclid_smooth"],
        "smooth-or-featured-euclid_smooth": [0.8],
    }), run.root / "morphology.parquet")
    assert app.load_objects(run).iloc[0]["smooth-or-featured-euclid_smooth"] == 0.8


def test_spanish_spiral_query_describes_the_selected_feature():
    from rarezas.llm.rules import rule_filter
    from rarezas.llm.schema import describe

    filt = rule_filter("las 20 galaxias espirales", {})
    assert filt["feature"] == "has-spiral-arms-euclid_yes"
    assert "Brazos espirales" in describe(filt)
    assert "rara" not in describe(filt)


def test_reprocessing_removes_stale_classification_before_mutating_a_run(
    tmp_path, synthetic_image, monkeypatch
):
    from rarezas.config import load_config, new_run
    from rarezas.pipeline import run_pipeline

    cfg = load_config()
    run = new_run(synthetic_image, cfg, run_id="rerun", runs_dir=tmp_path)
    classification = run.root / "morphology.parquet"
    classification.write_bytes(b"old")
    run.embeddings.write_bytes(b"old")
    monkeypatch.setattr("rarezas.pipeline.ingest", lambda *args, **kwargs: [])
    run_pipeline(synthetic_image, cfg, run_id="rerun", steps=["ingest"], runs_dir=tmp_path)
    assert not classification.exists()
    assert not run.embeddings.exists()


def test_embeddings_are_aligned_by_object_id(tmp_path):
    from rarezas.tables import write_parquet
    from rarezas.zoobot import load_embeddings

    run = SimpleNamespace(root=tmp_path, embeddings=tmp_path / "embeddings.npy")
    write_parquet(pd.DataFrame({"oid": [3, 17]}), tmp_path / "morphology.parquet")
    np.save(run.embeddings, np.array([[3, 0], [17, 0]]))
    vectors = load_embeddings(run, pd.DataFrame({"oid": [17, 3]}))
    assert vectors[:, 0].tolist() == [17, 3]
    with pytest.raises(ValueError, match="alinead"):
        load_embeddings(run, pd.DataFrame({"oid": [17]}))


def test_explanation_payload_describes_classification_not_anomalies(objects_fixture):
    from rarezas.llm.explain import build_payload

    objects = objects_fixture.copy()
    objects["morphology"] = "smooth-or-featured-euclid_featured-or-disk"
    objects["has-spiral-arms-euclid_yes"] = 0.6
    payload = build_payload(objects.iloc[0], objects)
    assert payload["clasificacion"] == "Aspecto: estructurado o disco"
    assert payload["caracteristicas"]["Brazos espirales: sí"] == pytest.approx(0.6)
    assert not {"s_lof", "s_iso", "s_morph"} & payload.keys()


def test_rare_query_is_not_misrepresented_as_classification_confidence(
    objects_fixture, embeddings_fixture, cfg_fixture, tmp_path
):
    from rarezas.llm.query import answer
    from support import FakeProvider, VOCAB

    result = answer(
        "las 10 más raras", FakeProvider(['{"order_by":"score","limit":10}']),
        objects_fixture, embeddings_fixture, VOCAB, cfg_fixture, tmp_path,
    )
    assert result.clarify and "rareza" in result.clarify.lower()
    assert result.rows.empty


def test_negated_spiral_query_rejects_an_inverted_model_response(
    objects_fixture, embeddings_fixture, cfg_fixture, tmp_path
):
    from rarezas.llm.query import answer
    from support import FakeProvider, VOCAB

    objects = objects_fixture.copy()
    objects["has-spiral-arms-euclid_yes"] = 0.1
    objects["has-spiral-arms-euclid_no"] = 0.8
    provider = FakeProvider([
        {"feature": "has-spiral-arms-euclid_yes"},
        {"feature": "has-spiral-arms-euclid_no"},
    ])
    result = answer("galaxias sin brazos espirales", provider, objects,
                    embeddings_fixture, VOCAB, cfg_fixture, tmp_path)
    assert result.filt["feature"] == "has-spiral-arms-euclid_no"
    assert result.attempts == 2


def test_conflicting_order_requests_clarification(
    objects_fixture, embeddings_fixture, cfg_fixture, tmp_path
):
    from rarezas.llm.query import answer
    from support import FakeProvider, VOCAB

    provider = FakeProvider([{"feature": "has-spiral-arms-euclid_yes"}])
    result = answer("galaxias espirales más brillantes", provider, objects_fixture,
                    embeddings_fixture, VOCAB, cfg_fixture, tmp_path)
    assert result.clarify
    assert provider.calls == 0
