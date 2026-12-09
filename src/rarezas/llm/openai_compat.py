"""Provider for any OpenAI-compatible chat endpoint (Ollama included)."""

from __future__ import annotations

import os

import httpx

from .base import ProviderError, extract_json


class _FormatRejected(Exception):
    """The server refused ``response_format``; try the next fallback."""


class OpenAICompatProvider:
    """``POST {base_url}/chat/completions`` with temperature 0."""

    name = "openai_compat"

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout_s: int = 120,
        api_key_env: str | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s
        self.api_key_env = api_key_env

    def _headers(self) -> dict[str, str]:
        if not self.api_key_env:
            return {}
        key = os.environ.get(self.api_key_env)
        if not key:
            raise ProviderError(
                f"falta la variable de entorno {self.api_key_env} con la clave de API"
            )
        return {"Authorization": f"Bearer {key}"}

    def _chat(self, messages: list[dict], response_format: dict | None) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
        }
        if response_format is not None:
            payload["response_format"] = response_format
        try:
            with httpx.Client(timeout=self.timeout_s) as client:
                response = client.post(
                    f"{self.base_url}/chat/completions",
                    json=payload,
                    headers=self._headers(),
                )
        except httpx.HTTPError as exc:
            raise ProviderError("no se pudo conectar con el modelo") from exc
        if response.status_code == 400:
            raise _FormatRejected(response.text[:200])
        if response.status_code >= 400:
            raise ProviderError(
                f"el modelo respondió con HTTP {response.status_code}: "
                f"{response.text[:200]}"
            )
        try:
            return response.json()["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ProviderError(
                "la respuesta del modelo no tiene el formato esperado"
            ) from exc

    def generate_structured(self, system: str, user: str, schema: dict) -> dict:
        """Ask for JSON, relaxing ``response_format`` if the server refuses it."""
        base_messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        prompt_only_messages = [
            {
                "role": "system",
                "content": f"{system}\nResponde solo con un objeto JSON.",
            },
            {"role": "user", "content": user},
        ]
        attempts: list[tuple[list[dict], dict | None]] = [
            (
                base_messages,
                {
                    "type": "json_schema",
                    "json_schema": {"name": "filtros", "schema": schema},
                },
            ),
            (base_messages, {"type": "json_object"}),
            (prompt_only_messages, None),
        ]
        last_error = ""
        for messages, response_format in attempts:
            try:
                content = self._chat(messages, response_format)
            except _FormatRejected as exc:
                last_error = str(exc)
                continue
            return extract_json(content)
        raise ProviderError(
            f"el servidor rechazó todas las formas de pedir JSON: {last_error}"
        )

    def generate_text(self, system: str, user: str, max_words: int) -> str:
        """Free-form Spanish text, hard-capped at ``max_words`` words."""
        content = self._chat(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            None,
        )
        words = content.split()
        if not words:
            raise ProviderError("el modelo devolvió una respuesta vacía")
        return " ".join(words[:max_words])
