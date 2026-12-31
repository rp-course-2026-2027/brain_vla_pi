#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
python=${VLA_PYTHON:-.venv/bin/python}
backend=openpi
packets=5
probe=true
adaptive=false
assist=false
baseline=false
horizon=8
while (( $# )); do
    case "$1" in
        --mock) backend=deterministic ;;
        --adaptive) adaptive=true ;;
        --assist) assist=true; packets=15; probe=false ;;
        --baseline) baseline=true ;;
        --horizon)
            [[ $# -ge 2 ]] || { echo "Missing horizon (1-15)" >&2; exit 2; }
            horizon=$2
            [[ $horizon =~ ^([1-9]|1[0-5])$ ]] || { echo "Expected horizon 1-15" >&2; exit 2; }
            shift ;;
        --clean) probe=false; packets=15 ;;
        --help)
            echo 'Usage: scripts/run_experiment.sh [--mock] [--clean] [--adaptive] [--assist] [--baseline] [--horizon N]'
            echo 'Default: warm up OpenPI, run 5 packets with a delayed second reply, save video and logs in outputs/.'
            echo '--mock uses the deterministic policy without a server. --clean runs 15 packets without added delay.'
            echo '--horizon N requests a fresh observation after at most N steps (default 8, range 1-15).'
            echo '--adaptive tries the requested horizon at reduced scales, then up to 3 reachable steps before replanning.'
            echo '--assist uses RGB waypoints and scripted grip with policy speed correction. Implies --clean.'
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

args=(--backend "$backend" --packets "$packets" --max-age-ms 500 --horizon "$horizon" --video)
if [[ $assist == true ]]; then
    if [[ $baseline == true || $horizon != 8 || $adaptive == true ]]; then
        echo "--assist requires default pose, horizon 8 and no --adaptive" >&2
        exit 2
    fi
    args+=(--assist)
fi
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
