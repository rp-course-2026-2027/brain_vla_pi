#!/usr/bin/env bash
set -euo pipefail

if [[ ${1:-} == --help ]]; then
    echo 'Usage: scripts/start_server.sh'
    echo 'Serve pi05_droid on 127.0.0.1. Overrides: OPENPI_DIR, OPENPI_DATA_HOME, OPENPI_CHECKPOINT, OPENPI_PORT.'
    exit 0
fi
if (( $# )); then
    echo 'Unexpected arguments. See scripts/start_server.sh --help' >&2
    exit 2
fi

openpi=${OPENPI_DIR:-"$HOME/pi05-droid/openpi"}
export OPENPI_DATA_HOME=${OPENPI_DATA_HOME:-"$HOME/pi05-droid/cache"}
export XLA_PYTHON_CLIENT_PREALLOCATE=${XLA_PYTHON_CLIENT_PREALLOCATE:-false}
checkpoint=${OPENPI_CHECKPOINT:-"$OPENPI_DATA_HOME/openpi-assets/checkpoints/pi05_droid"}
port=${OPENPI_PORT:-8000}

if [[ ! -x "$openpi/.venv/bin/python" ]]; then
    echo "Missing OpenPI environment: $openpi/.venv/bin/python. Check OPENPI_DIR." >&2
    exit 1
fi
if [[ ! -d "$checkpoint/params" || ! -d "$checkpoint/assets" ]]; then
    echo "Missing params or assets in $checkpoint. Check OPENPI_CHECKPOINT." >&2
    exit 1
fi

# The stock serve_policy.py binds to 0.0.0.0. Keep this service on loopback.
checkpoint=$(cd "$checkpoint" && pwd)
if [[ $OPENPI_DATA_HOME != /* ]]; then
    export OPENPI_DATA_HOME="$PWD/$OPENPI_DATA_HOME"
fi
cd "$openpi"
exec .venv/bin/python -u - "$checkpoint" "$port" <<'PY'
import logging
import sys

port = int(sys.argv[2])
if not 1 <= port <= 65535:
    raise SystemExit("OPENPI_PORT must be between 1 and 65535")

from openpi.policies import policy_config
from openpi.serving import websocket_policy_server
from openpi.training import config

logging.basicConfig(level=logging.INFO)
checkpoint = sys.argv[1]
print(f"Loading pi05_droid from {checkpoint}")
policy = policy_config.create_trained_policy(config.get_config("pi05_droid"), checkpoint)
server = websocket_policy_server.WebsocketPolicyServer(
    policy=policy, host="127.0.0.1", port=port, metadata=policy.metadata,
)
print(f"Model loaded. Starting ws://127.0.0.1:{port}")
server.serve_forever()
PY
