import os
import pty
import re
import select
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts" / "probar-app.command"


def _launcher_env(tmp_path, *, image="", cancel=False, fail_pipeline=False):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    command_log = tmp_path / "commands.log"
    osascript = bin_dir / "osascript"
    osascript.write_text(
        '#!/bin/sh\n'
        'if [ "$PICKER_CANCEL" = "1" ]; then exit 1; fi\n'
        'printf "%s\\n" "$SELECTED_IMAGE"\n'
    )
    osascript.chmod(0o755)
    uv = bin_dir / "uv"
    uv.write_text(
        '#!/bin/sh\n'
        'printf "<%s>" "$@" >> "$COMMAND_LOG"\n'
        'printf "\\n" >> "$COMMAND_LOG"\n'
        'if [ "$2" = "streamlit" ]; then printf "%s\\n" "$RAREZAS_RUN_ID" >> "$COMMAND_LOG"; fi\n'
        'if [ "$2" = "rarezas" ] && [ -n "${PIPELINE_DELAY:-}" ]; then sleep "$PIPELINE_DELAY"; fi\n'
        'if [ "$FAIL_PIPELINE" = "1" ] && [ "$2" = "rarezas" ]; then\n'
        '  echo "pipeline failed" >&2\n'
        '  exit 7\n'
        'fi\n'
    )
    uv.chmod(0o755)
    return {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "COMMAND_LOG": str(command_log),
        "SELECTED_IMAGE": image,
        "PICKER_CANCEL": "1" if cancel else "0",
        "FAIL_PIPELINE": "1" if fail_pipeline else "0",
    }, command_log


def _run_launcher(env):
    return subprocess.run(
        ["bash", str(LAUNCHER)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_launcher_processes_selected_image_then_starts_streamlit(tmp_path):
    image = str(tmp_path / "galaxy image.jpg")
    env, command_log = _launcher_env(tmp_path, image=image)

    result = _run_launcher(env)

    assert result.returncode == 0
    pipeline, streamlit, run_id = command_log.read_text().splitlines()
    assert re.fullmatch(
        re.escape(f"<run><rarezas><run><--image><{image}><--run-id>")
        + r"<lanzador-[0-9-]+>",
        pipeline,
    )
    assert pipeline.endswith(f"<{run_id}>")
    assert streamlit == "<run><streamlit><run><app.py><--server.headless=false>"
    assert "Analizando" in result.stdout
    assert "Análisis completado" in result.stdout


def test_launcher_animates_while_pipeline_is_running(tmp_path):
    env, _ = _launcher_env(tmp_path, image="/tmp/input.jpg")
    env["PIPELINE_DELAY"] = "0.5"
    master, slave = pty.openpty()
    try:
        process = subprocess.Popen(
            ["bash", str(LAUNCHER)],
            cwd=ROOT,
            env=env,
            stdout=slave,
            stderr=subprocess.PIPE,
        )
        os.close(slave)
        slave = -1
        output = b""
        while process.poll() is None:
            ready, _, _ = select.select([master], [], [], 5)
            assert ready, "El lanzador no mostró progreso"
            output += os.read(master, 4096)
            if output.count(b"\r") >= 2:
                break
        _, error = process.communicate(timeout=10)
        assert process.returncode == 0, error
        assert b"Analizando" in output
        assert output.count(b"\r") >= 2
    finally:
        if slave >= 0:
            os.close(slave)
        os.close(master)


def test_launcher_cancel_exits_without_running_commands(tmp_path):
    env, command_log = _launcher_env(tmp_path, cancel=True)

    result = _run_launcher(env)

    assert result.returncode == 0
    assert "Selección cancelada" in result.stdout
    assert not command_log.exists()


def test_launcher_does_not_start_streamlit_when_pipeline_fails(tmp_path):
    env, command_log = _launcher_env(
        tmp_path, image="/tmp/input.jpg", fail_pipeline=True
    )

    result = _run_launcher(env)

    assert result.returncode == 7
    assert "pipeline failed" in result.stderr
    assert re.fullmatch(
        r"<run><rarezas><run><--image></tmp/input.jpg><--run-id><lanzador-[0-9-]+>\n",
        command_log.read_text(),
    )
