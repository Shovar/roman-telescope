"""Provider factory and per-call JSONL log."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

from .base import ProviderError

PROVIDERS = ("openai_compat", "opencode")


def make_provider(
    cfg: dict,
    provider_name: str | None = None,
    model: str | None = None,
):
    """Build the provider named in ``cfg["llm"]`` (or the override)."""
    llm = cfg.get("llm", {})
    name = provider_name or llm.get("provider", "openai_compat")
    model_name = model or llm.get("model")
    if not model_name:
        raise ProviderError("no hay modelo configurado en llm.model")
    timeout_s = int(llm.get("timeout_s", 120))

    if name == "openai_compat":
        from .openai_compat import OpenAICompatProvider

        return OpenAICompatProvider(
            base_url=llm.get("base_url", "http://localhost:11434/v1"),
            model=model_name,
            timeout_s=timeout_s,
            api_key_env=llm.get("api_key_env"),
        )
    if name == "opencode":
        try:
            from .opencode import OpenCodeProvider
        except ImportError as exc:  # Task 20 ships the module
            raise ProviderError(
                "el proveedor opencode aún no está disponible en esta versión"
            ) from exc
        return OpenCodeProvider(model=model_name, timeout_s=timeout_s)
    raise ProviderError(
        f"proveedor desconocido: {name}; usa uno de {', '.join(PROVIDERS)}"
    )


def _slug(value: object) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(value or "unknown")).strip("-")
    return text or "unknown"


def record_call(results_dir: Path, **row) -> None:
    """Append one JSONL line per model call under ``results_dir``.

    Known keys are normalised so every line has the same shape; anything else
    is kept verbatim.  A ``payload`` argument is stored only as a sha256.
    """
    payload = row.pop("payload", None)
    payload_sha = row.pop("payload_sha256", None)
    if payload is not None and payload_sha is None:
        canonical = json.dumps(
            payload, sort_keys=True, ensure_ascii=False, default=str
        )
        payload_sha = sha256(canonical.encode("utf-8")).hexdigest()
    ts = row.pop("ts", None) or datetime.now(timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    record = {
        "ts": ts,
        "provider": row.pop("provider", None),
        "model": row.pop("model", None),
        "kind": row.pop("kind", None),
        "latency_s": row.pop("latency_s", None),
        "ok": bool(row.pop("ok", False)),
        "error": row.pop("error", None),
        "payload_sha256": payload_sha,
    }
    record.update(row)

    path = Path(results_dir) / (
        f"{ts[:10]}-{_slug(record['provider'])}-{_slug(record['model'])}.jsonl"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
