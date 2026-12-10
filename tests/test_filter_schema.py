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


def test_color_blanco_and_neutro_are_the_same_filter():
    assert parse_filter({"color": "blanco"}, VOCAB) == {"color": "blanco"}
    assert parse_filter({"color": "Neutro"}, VOCAB) == {"color": "blanco"}
    with pytest.raises(FilterError):
        parse_filter({"color": "verde"}, VOCAB)


def test_execute_color_blanco_is_the_neutral_band(
    objects_fixture, embeddings_fixture, cfg_fixture
):
    objects = objects_fixture.copy()
    objects.loc[0, "color_index"] = 0.5
    objects.loc[1, "color_index"] = -0.5
    objects.loc[2, "color_index"] = 0.0
    out = execute(
        parse_filter({"color": "blanco", "limit": 100}, VOCAB),
        objects,
        embeddings_fixture,
        cfg_fixture,
    )
    assert list(out["oid"]) == [2]


def test_tipo_and_forma_expand_to_measured_filters():
    assert parse_filter({"tipo": "estrella"}, VOCAB) == {"p_star_min": 0.80}
    assert parse_filter({"tipo": "galaxia"}, VOCAB) == {"p_star_max": 0.80}
    assert parse_filter({"forma": "alargada"}, VOCAB) == {"ellipticity_min": 0.45}
    assert parse_filter({"forma": "redonda"}, VOCAB) == {"ellipticity_max": 0.20}
    with pytest.raises(FilterError):
        parse_filter({"tipo": "cometa"}, VOCAB)
    with pytest.raises(FilterError, match="forma"):
        parse_filter({"forma": "espiral"}, VOCAB)


def test_presets_keep_the_stricter_explicit_bound():
    assert parse_filter(
        {"forma": "alargada", "ellipticity_min": 0.60}, VOCAB
    )["ellipticity_min"] == 0.60
    assert parse_filter(
        {"forma": "alargada", "ellipticity_min": 0.30}, VOCAB
    )["ellipticity_min"] == 0.45
    assert parse_filter({"forma": "muy alargada"}, VOCAB)[
        "ellipticity_min"
    ] == 0.60


def test_clarify_mixed_with_filters_keeps_the_filters():
    filt = parse_filter(
        {"limit": 5, "color": "blanco", "clarify": "¿Qué buscas?"}, VOCAB
    )
    assert filt == {"limit": 5, "color": "blanco"}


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


def test_execute_tipo_uses_p_star(objects_fixture, embeddings_fixture, cfg_fixture):
    objects = objects_fixture.assign(
        p_star=[0.9 if index % 2 else 0.1 for index in range(len(objects_fixture))]
    )
    stars = execute(
        parse_filter({"tipo": "estrella", "limit": 100}, VOCAB),
        objects,
        embeddings_fixture,
        cfg_fixture,
    )
    galaxies = execute(
        parse_filter({"tipo": "galaxia", "limit": 100}, VOCAB),
        objects,
        embeddings_fixture,
        cfg_fixture,
    )
    assert len(stars) == 30 and (stars["p_star"] >= 0.80).all()
    assert len(galaxies) == 30 and (galaxies["p_star"] <= 0.80).all()


def test_execute_explains_missing_p_star(
    objects_fixture, embeddings_fixture, cfg_fixture
):
    with pytest.raises(FilterError, match="p_star"):
        execute(
            parse_filter({"tipo": "galaxia"}, VOCAB),
            objects_fixture,
            embeddings_fixture,
            cfg_fixture,
        )


def test_similar_to_overrides_order_by(objects_fixture, embeddings_fixture, cfg_fixture):
    target = 5
    filt = parse_filter(
        {"similar_to": target, "order_by": "score", "limit": 10}, VOCAB
    )
    assert filt == {"similar_to": target, "limit": 10}
    assert describe(filt) == f"los 10 objetos más parecidos al objeto {target}"
    out = execute(filt, objects_fixture, embeddings_fixture, cfg_fixture)
    assert out["distance"].is_monotonic_increasing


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


def test_similar_to_reports_missing_embeddings(objects_fixture, cfg_fixture):
    with pytest.raises(FilterError, match="embeddings"):
        execute({"similar_to": 0}, objects_fixture, None, cfg_fixture)


def test_describe_names_the_star_probability():
    f = parse_filter({"tipo": "estrella", "limit": 10}, VOCAB)
    assert describe(f) == (
        "los 10 objetos con mayor confianza principal con probabilidad de estrella ≥ 0,8"
    )


def test_describe_is_deterministic():
    f = parse_filter(
        {"order_by": "score", "limit": 20, "ellipticity_min": "vocab:alargada"}, VOCAB
    )
    assert describe(f) == (
        "los 20 objetos con mayor confianza principal con elipticidad ≥ 0,45"
    )


def test_area_size_flux_and_saturation_are_whitelisted():
    parsed = parse_filter(
        {
            "area_min": 100,
            "size_max": 40,
            "flux_min": 1.5,
            "saturation_frac_max": 0.1,
            "order_by": "flux",
        },
        VOCAB,
    )
    assert parsed == {
        "area_min": 100.0,
        "size_max": 40.0,
        "flux_min": 1.5,
        "saturation_frac_max": 0.1,
        "order_by": "flux",
    }
    assert describe(parsed).startswith("los más brillantes")


def test_max_distance_only_with_similar_to():
    with pytest.raises(FilterError, match="similar_to"):
        parse_filter({"max_distance": 0.4}, VOCAB)
    parsed = parse_filter({"similar_to": 3, "max_distance": 0.4}, VOCAB)
    assert parsed == {"similar_to": 3, "max_distance": 0.4}
    assert "distancia ≤ 0,4" in describe(parsed)


def test_execute_area_and_flux_filters(objects_fixture, embeddings_fixture, cfg_fixture):
    objects = objects_fixture.assign(
        flux=[float(index) for index in range(len(objects_fixture))],
        size=[float(index) for index in range(len(objects_fixture))],
        saturation_frac=0.0,
    )
    out = execute(
        {
            "area_min": 1000.0,
            "flux_max": 20.0,
            "size_max": 20.0,
            "saturation_frac_max": 0.5,
            "order_by": "area",
            "limit": 100,
        },
        objects,
        embeddings_fixture,
        cfg_fixture,
    )
    assert len(out) > 0
    assert (out.area >= 1000).all() and (out.flux <= 20).all()
    assert (out["size"] <= 20).all()


def test_execute_similarity_radius(objects_fixture, embeddings_fixture, cfg_fixture):
    out = execute(
        {"similar_to": 0, "max_distance": 0.0, "limit": 50},
        objects_fixture,
        embeddings_fixture,
        cfg_fixture,
    )
    assert len(out) == 0
    out = execute(
        {"similar_to": 0, "max_distance": 2.0, "limit": 50},
        objects_fixture,
        embeddings_fixture,
        cfg_fixture,
    )
    assert len(out) == 50 and (out.distance <= 2.0).all()
