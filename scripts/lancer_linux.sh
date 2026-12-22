#!/usr/bin/env bash
# Start SpaghUI from any working directory, including paths containing spaces.
set -euo pipefail

script=$(readlink -f -- "${BASH_SOURCE[0]}")
cd -- "$(dirname -- "$script")/.."
if [[ ! -f app.py ]]; then
    echo "Place this script in the SpaghUI scripts directory." >&2
    exit 1
fi

unset PYTHONHOME PYTHONPATH
for env_dir in .venv venv; do
    if [[ -f $env_dir/pyvenv.cfg && -x $env_dir/bin/python ]]; then
        export VIRTUAL_ENV="$PWD/$env_dir"
        export PATH="$VIRTUAL_ENV/bin:$PATH"
        launch=("$VIRTUAL_ENV/bin/python" -X utf8 -X faulthandler -u -B app.py)
        # MCP has its own parser and must keep stdout available for the protocol.
        for arg in "$@"; do
            case "$arg" in
                --mcp|--stop-server|--supervise-console|-h|--help) exec "${launch[@]}" "$@" ;;
            esac
        done
        if [[ -z ${DISPLAY:-} && -z ${WAYLAND_DISPLAY:-} ]]; then
            set -- --no-browser "$@"
        fi
        exec "${launch[@]}" --supervise-console --console "$@"
    fi
done

echo "No Linux virtual environment found. Run bash scripts/installer_linux.sh first." >&2
exit 1
