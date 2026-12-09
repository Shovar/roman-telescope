import subprocess

import httpx

from rarezas.config import load_config
from rarezas.llm.catalog import list_models


def raise_connect_error(*args, **kwargs):
    raise httpx.ConnectError("down")


def raise_missing_binary(*args, **kwargs):
    raise FileNotFoundError("opencode")


def test_catalog_falls_back_quietly(monkeypatch):
    monkeypatch.setattr(httpx, "get", raise_connect_error)
    monkeypatch.setattr(subprocess, "run", raise_missing_binary)
    assert list_models("openai_compat", load_config()) == []
    assert list_models("opencode", load_config()) == []
