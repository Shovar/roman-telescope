"""Model catalogs for the providers, with a quiet failure mode."""

from __future__ import annotations

import subprocess

import httpx

from .opencode import ENV_CLEAN


def list_models(provider_name: str, cfg: dict) -> list[str]:
    """Return available model ids, or ``[]`` when the provider cannot answer."""
    llm = cfg.get("llm", {})
    try:
        if provider_name == "openai_compat":
            base_url = str(llm.get("base_url", "http://localhost:11434/v1")).rstrip(
                "/"
            )
            response = httpx.get(f"{base_url}/models", timeout=5)
            response.raise_for_status()
            return [
                str(item["id"]) for item in response.json().get("data", [])
            ]
        if provider_name == "opencode":
            binary = str(llm.get("binary", "opencode"))
            result = subprocess.run(
                [binary, "models"],
                env=ENV_CLEAN,
                capture_output=True,
                text=True,
                timeout=10,
            )
            if result.returncode != 0:
                return []
            return [
                line.strip()
                for line in result.stdout.splitlines()
                if "/" in line.strip()
            ]
    except Exception:  # noqa: BLE001 - the UI degrades to a free-text model
        return []
    return []
