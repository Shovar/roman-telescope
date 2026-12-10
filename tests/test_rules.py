from rarezas.llm.rules import rule_filter
from support import VOCAB


def test_interesting_query_needs_clarification():
    assert rule_filter("interesting objects", VOCAB) is None


def test_colour_and_shape_without_a_number():
    assert rule_filter("red objects", VOCAB) == {
        "color": "rojo",
        "order_by": "score",
    }
    assert rule_filter("very elongated sources", VOCAB) == {
        "ellipticity_min": 0.60,
        "order_by": "score",
    }
    assert rule_filter("the diffuse ones", VOCAB) == {"C_max": 1.0, "order_by": "score"}


def test_top_n_and_order_words():
    assert rule_filter("the 10 rarest", VOCAB) is None
    assert rule_filter("the 20 largest sources", VOCAB) == {
        "order_by": "area",
        "limit": 20,
    }
    assert rule_filter("the 5 brightest", VOCAB) == {
        "order_by": "flux",
        "limit": 5,
    }


def test_similar_reference_and_region():
    assert rule_filter("similar to object 42", VOCAB) == {"similar_to": 42}
    assert rule_filter("very similar to 7", VOCAB) == {
        "similar_to": 7,
        "max_distance": 0.3,
    }
    assert rule_filter("objects in the bottom right corner", VOCAB)[
        "region"
    ] == {
        "x": [0.5, 1.0],
        "y": [0.5, 1.0],
    }
    assert rule_filter("elongated in the left half", VOCAB)["region"] == {
        "x": [0.0, 0.5],
        "y": [0.0, 1.0],
    }


def test_vague_query_has_no_rule_filter():
    assert rule_filter("find something rare", VOCAB) is None
    assert rule_filter("what do you recommend?", VOCAB) is None


def test_spiral_negation_and_unsupported_combinations():
    assert rule_filter("galaxies without spiral arms", VOCAB)["feature"] == (
        "has-spiral-arms-euclid_no"
    )
    assert rule_filter("spirals without a bar", VOCAB) is None
    assert rule_filter("spirals with rings", VOCAB) is None
    assert rule_filter("spirals brightest", VOCAB) is None


def test_edge_on_bulge_is_one_supported_question():
    from rarezas.llm.rules import unsupported_features

    assert not unsupported_features("edge-on rounded bulge")
