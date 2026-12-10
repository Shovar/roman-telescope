"""English prompts for interpreting queries and describing objects."""

from __future__ import annotations

import json

from .schema import FILTER_SCHEMA

QUERY_SYSTEM = (
    "Translate the query about astronomical objects into valid JSON according "
    "to the schema. Reply with JSON only.\n"
    f"{json.dumps(FILTER_SCHEMA, ensure_ascii=False, indent=2)}\n"
    "Use feature for one of the listed Zoobot features; results are sorted by "
    "the joint probability of that feature; do not combine feature with another "
    "order except similarity. feature_min is its optional threshold. score is "
    "the confidence of the primary answer, not rarity. Probabilities are "
    "estimates, not certainties. Do not invent classes: for example there is no "
    "ring class. If something requested is not represented, return clarify. "
    "Rarity is not computed: ask for a specific feature instead of equating "
    "rarity with confidence. There is no binary galaxy classifier. Do not use "
    "tipo, p_star or interest: they are not computed in this run. forma "
    "represents measurements, not Zoobot classes. Use limit 20 by default, "
    "region in fractions of width and height, and similar_to to search by "
    "similarity. Example: \"20 spiral galaxies\" → "
    '{"feature":"has-spiral-arms-euclid_yes","limit":20}. '
    "Example: \"objects with a strong bar\" → "
    '{"feature":"bar-euclid_strong","limit":20}.'
)

EXPLAIN_SYSTEM = (
    "Explain the sheet of an astronomical object in English. "
    "Maximum 80 words and minimum 40, in three parts: what makes it "
    "distinctive, what it resembles, and what is worth checking. "
    "Cite only numbers that appear in the sheet JSON; do not invent "
    "numbers or classify the object. "
    "Reply in prose, without lists or headings."
)
