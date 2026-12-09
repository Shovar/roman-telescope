from pathlib import Path

import pytest

from rarezas.llm.base import ProviderError
from rarezas.llm.opencode import OpenCodeProvider
from rarezas.llm.schema import FILTER_SCHEMA
from support import write_fake_opencode


def test_opencode_runs_in_empty_temp_dir_without_tools(tmp_path):
    fake = write_fake_opencode(
        tmp_path, stdout='{"order_by":"score","limit":3}'
    )
    provider = OpenCodeProvider(
        model="github-copilot/claude-sonnet-5",
        timeout_s=10,
        binary=str(fake),
    )
    assert provider.generate_structured("s", "u", FILTER_SCHEMA)["limit"] == 3
    log = Path(str(fake) + ".log").read_text()
    assert "--model github-copilot/claude-sonnet-5" in log
    assert "--auto" not in log
    cwd = [
        line for line in log.splitlines() if line.startswith("cwd=")
    ][0].removeprefix("cwd=")
    assert str(Path.cwd()) != cwd and Path(cwd).name.startswith("tmp")


def test_opencode_strips_code_fence_and_reports_failure(tmp_path):
    fake = write_fake_opencode(
        tmp_path, stdout='```json\n{"a":1}\n```\nlisto'
    )
    provider = OpenCodeProvider("m", 10, str(fake))
    assert provider.generate_structured("s", "u", FILTER_SCHEMA) == {"a": 1}

    failing = write_fake_opencode(tmp_path, exit_code=2, stderr="model not found")
    with pytest.raises(ProviderError, match="model not found"):
        OpenCodeProvider("m", 10, str(failing)).generate_structured(
            "s", "u", FILTER_SCHEMA
        )
