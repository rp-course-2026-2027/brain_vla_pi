#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
python=${VLA_PYTHON:-.venv/bin/python}
backend=openpi
packets=5
probe=true
adaptive=false
baseline=false
while (( $# )); do
    case "$1" in
        --mock) backend=deterministic ;;
        --adaptive) adaptive=true ;;
        --baseline) baseline=true ;;
        --clean) probe=false; packets=15 ;;
        --help)
            echo 'Usage: scripts/run_experiment.sh [--mock] [--clean] [--adaptive] [--baseline]'
            echo 'Default: warm up OpenPI, run 5 packets with a delayed second reply, save video and logs in outputs/.'
            echo '--mock uses the deterministic policy without a server. --clean runs 15 packets without added delay.'
            echo '--adaptive tries full packets at reduced scales, then up to 3 reachable steps before replanning.'
            echo '--baseline restores the original inspection pose and camera views.'
            echo 'Overrides: VLA_PYTHON, OPENPI_PORT, MUJOCO_GL.'
            exit 0 ;;
        *) echo "Unknown option: $1. See scripts/run_experiment.sh --help" >&2; exit 2 ;;
    esac
    shift
done

if [[ ! -x "$python" ]]; then
    echo "Missing project Python: $python. Create .venv and install requirements.txt." >&2
    exit 1
fi
for model in franka_emika_panda stanford_tidybot; do
    if [[ ! -f "external/mujoco_menagerie/$model/scene.xml" ]]; then
        echo "Missing $model. See README.md, Загрузка моделей." >&2
        exit 1
    fi
done
if [[ $(uname -s) == Linux ]]; then
    export MUJOCO_GL=${MUJOCO_GL:-egl}
fi

args=(--backend "$backend" --packets "$packets" --max-age-ms 500 --video)
if [[ $baseline == true ]]; then
    args+=(--baseline)
fi
if [[ $adaptive == true ]]; then
    args+=(--adaptive)
fi
if [[ $probe == true ]]; then
    args+=(--probe-late)
fi
if [[ $backend == openpi ]]; then
    connection=(--host 127.0.0.1 --port "${OPENPI_PORT:-8000}" --timeout 120)
    # Compile the first inference outside the measured loop. Discard its actions.
    echo 'Warming up pi05_droid on a saved observation...'
    "$python" -m vla --backend openpi "${connection[@]}" --input data/droid_frame0.npz
    args+=("${connection[@]}")
fi
exec "$python" -m scripts.run_closed_loop "${args[@]}"
