#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
python_bin="${PYTHON:-python}"
if [[ "${1:-}" == "--background" ]]; then
    shift
    mkdir -p results
    log=$(mktemp "results/step21-console-$(date +%Y%m%d-%H%M%S)-XXXXXX.log")
    nohup "$python_bin" run_step21.py "$@" >"$log" 2>&1 </dev/null &
    pid=$!
    echo "PID $pid"
    echo "LOG $PWD/$log"
    echo "Follow with: tail --pid=$pid -n 25 -F '$PWD/$log'"
    exit 0
fi
exec "$python_bin" run_step21.py "$@"
