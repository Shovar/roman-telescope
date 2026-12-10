#!/bin/bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$ROOT"
export PATH="$PATH:$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin"

if ! image=$(osascript -e 'POSIX path of (choose file with prompt "Elige una imagen para procesar" of type {"public.image"})' 2>/dev/null); then
    echo "Selección cancelada."
    exit 0
fi

if [[ -z "$image" ]]; then
    echo "No se seleccionó ninguna imagen." >&2
    exit 1
fi

run_id="lanzador-$(date '+%Y%m%d-%H%M%S')-$$"
echo "Analizando la imagen; puede tardar varios minutos..."

spinner_pid=""
stop_spinner() {
    if [[ -n "$spinner_pid" ]]; then
        kill "$spinner_pid" 2>/dev/null || true
        wait "$spinner_pid" 2>/dev/null || true
        spinner_pid=""
        printf '\r\033[K'
    fi
}
trap stop_spinner EXIT
if [[ -t 1 ]]; then
    (
        while :; do
            for frame in '|' '/' '-' '\'; do
                printf '\rAnalizando %s ' "$frame"
                sleep 0.15
            done
        done
    ) &
    spinner_pid=$!
fi

if uv run rarezas run --image "$image" --run-id "$run_id"; then
    stop_spinner
else
    status=$?
    stop_spinner
    echo "No se pudo analizar la imagen; revisa el error anterior." >&2
    exit "$status"
fi

echo "Análisis completado. Abriendo la aplicación..."
export RAREZAS_RUN_ID="$run_id"
uv run streamlit run app.py --server.headless=false
