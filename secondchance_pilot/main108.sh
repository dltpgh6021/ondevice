#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export SC_PREVIOUS="${SC_PREVIOUS:-$HOME/ondevice-secondchance/secondchance_pilot}"
export SC_CHECKOUT="${SC_CHECKOUT:-$SC_PREVIOUS/work/secondchance}"
python="$SC_PREVIOUS/work/venv/bin/python"
case "${1:-}" in
    status)
        if [[ -f results/main108/status.json ]]; then cat results/main108/status.json; echo; fi
        if [[ -f results/main108.log ]]; then tail -n 8 results/main108.log; fi
        exit 0 ;;
    check|start) ;;
    *) echo 'Usage: bash main108.sh check | start | status'; exit 2 ;;
esac
if [[ ! -x "$python" || ! -f "$SC_PREVIOUS/results/sc_pa_night/settings.json" ]]; then
    echo "Cannot locate the previous pilot environment or results under $SC_PREVIOUS"
    echo 'Set SC_PREVIOUS to the directory containing work/ and results/sc_pa_night/.'
    exit 1
fi
if [[ "$1" == check ]]; then exec "$python" -u main108.py check; fi
mkdir -p results
nohup "$python" -u main108.py run >>results/main108.log 2>&1 </dev/null &
echo "Started PID $!. Follow: tail -f results/main108.log"
