from rarezas.llm.rules import rule_filter
from support import VOCAB


def test_interesting_query_uses_the_interest_order():
    assert rule_filter("objetos interesantes", VOCAB) == {"order_by": "interest"}


def test_colour_and_shape_without_a_number():
    assert rule_filter("objetos rojos", VOCAB) == {
        "color": "rojo",
        "order_by": "score",
    }
    assert rule_filter("galaxias muy alargadas", VOCAB) == {
        "p_star_max": 0.80,
        "ellipticity_min": 0.60,
        "order_by": "score",
    }
    assert rule_filter("las difusas", VOCAB) == {"C_max": 1.0, "order_by": "score"}


def test_top_n_and_order_words():
    assert rule_filter("las 10 más raras", VOCAB) == {"order_by": "score", "limit": 10}
    assert rule_filter("las 20 galaxias más grandes", VOCAB) == {
        "order_by": "area",
        "limit": 20,
        "p_star_max": 0.80,
    }
    assert rule_filter("las 5 más brillantes", VOCAB) == {
        "order_by": "flux",
        "limit": 5,
    }


def test_similar_reference_and_region():
    assert rule_filter("parecidos al objeto 42", VOCAB) == {"similar_to": 42}
    assert rule_filter("muy parecidos al 7", VOCAB) == {
        "similar_to": 7,
        "max_distance": 0.3,
    }
    assert rule_filter("objetos de la esquina inferior derecha", VOCAB)[
        "region"
    ] == {
        "x": [0.5, 1.0],
        "y": [0.5, 1.0],
    }
    assert rule_filter("alargadas de la mitad izquierda", VOCAB)["region"] == {
        "x": [0.0, 0.5],
        "y": [0.0, 1.0],
    }


def test_vague_query_has_no_rule_filter():
    assert rule_filter("busca algo raro", VOCAB) is None
    assert rule_filter("¿qué me recomiendas?", VOCAB) is None
