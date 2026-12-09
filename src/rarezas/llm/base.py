"""LLM providers: protocol, typed errors and tolerant JSON extraction."""

from __future__ import annotations

import json
from typing import Protocol


class ProviderError(Exception):
    """The provider could not be reached or returned unusable output."""


class FilterError(Exception):
    """The proposed filter is not part of the whitelist schema."""


class QueryError(Exception):
    """A natural-language query could not be turned into a valid filter."""


class ExplainError(Exception):
    """An explanation failed validation after the retry."""


class LLMProvider(Protocol):
    """What the query and explanation flows need from a model."""

    name: str
    model: str

    def generate_structured(
        self, system: str, user: str, schema: dict
    ) -> dict: ...

    def generate_text(self, system: str, user: str, max_words: int) -> str: ...


def extract_json(text: str) -> dict:
    """Return the first balanced JSON object in ``text``.

    Tolerates markdown fences and prose before or after the object.  Raises
    ``ProviderError`` when there is no parseable object at all.
    """
    for start, char in enumerate(text):
        if char != "{":
            continue
        depth = 0
        in_string = False
        escaped = False
        for index in range(start, len(text)):
            current = text[index]
            if in_string:
                if escaped:
                    escaped = False
                elif current == "\\":
                    escaped = True
                elif current == '"':
                    in_string = False
                continue
            if current == '"':
                in_string = True
            elif current == "{":
                depth += 1
            elif current == "}":
                depth -= 1
                if depth == 0:
                    chunk = text[start : index + 1]
                    try:
                        parsed = json.loads(chunk)
                    except json.JSONDecodeError:
                        break
                    if isinstance(parsed, dict):
                        return parsed
                    break
    raise ProviderError("la respuesta del modelo no contiene un objeto JSON válido")
