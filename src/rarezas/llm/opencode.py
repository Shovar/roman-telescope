"""Provider that shells out to ``opencode run`` in an empty temp directory."""

from __future__ import annotations

import os
import subprocess
import tempfile

from .base import ProviderError, extract_json


def _clean_env() -> dict[str, str]:
    """Environment without API keys or tokens, so OpenCode sees no credentials."""
    clean = {}
    for key, value in os.environ.items():
        upper = key.upper()
        if "API_KEY" in upper or upper.endswith(("_TOKEN", "_SECRET", "_PASSWORD")):
            continue
        clean[key] = value
    return clean


ENV_CLEAN = _clean_env()


class OpenCodeProvider:
    """Run one prompt per call with no tools and no workspace to read."""

    name = "opencode"

    def __init__(self, model: str, timeout_s: int = 120, binary: str = "opencode"):
        self.model = model
        self.timeout_s = timeout_s
        self.binary = binary

    def _run(self, prompt: str) -> str:
        command = [
            self.binary,
            "run",
            "--model",
            self.model,
            "--format",
            "json",
            prompt,
        ]
        with tempfile.TemporaryDirectory() as cwd:
            try:
                result = subprocess.run(
                    command,
                    cwd=cwd,
                    env=ENV_CLEAN,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_s,
                )
            except FileNotFoundError as exc:
                raise ProviderError(
                    f"no se encontró el ejecutable {self.binary}"
                ) from exc
            except subprocess.TimeoutExpired as exc:
                raise ProviderError("el modelo no respondió a tiempo") from exc
        if result.returncode != 0:
            lines = [
                line.strip()
                for line in (result.stderr or result.stdout).splitlines()
                if line.strip()
            ]
            detail = lines[-1] if lines else f"código {result.returncode}"
            raise ProviderError(f"opencode falló: {detail}")
        return result.stdout

    def generate_structured(self, system: str, user: str, schema: dict) -> dict:
        prompt = f"{system}\n\n{user}\n\nResponde solo con JSON."
        return extract_json(self._run(prompt))

    def generate_text(self, system: str, user: str, max_words: int) -> str:
        prompt = (
            f"{system}\n\n{user}\n\n"
            f"Responde en español en un máximo de {max_words} palabras."
        )
        words = self._run(prompt).split()
        if not words:
            raise ProviderError("el modelo devolvió una respuesta vacía")
        return " ".join(words[:max_words])
