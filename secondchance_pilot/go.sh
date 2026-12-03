#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-}" in
    pilot|quant|sizes) ;;
    *) echo 'Usage: bash go.sh pilot | quant | sizes'; exit 2 ;;
esac
if [[ ! -x work/venv/bin/python || ! -e work/secondchance/.git ]]; then
    bash setup.sh
fi
py=work/venv/bin/python
case "$1" in
    pilot)
        "$py" verify_runner.py
        "$py" -u run.py run --size 4B --precision FP16
        ;;
    quant)
        for precision in FP16 Q8 Q4; do
            "$py" -u run.py run --size 4B --precision "$precision"
        done
        ;;
    sizes)
        for size in 4B 1.7B 0.6B; do
            for precision in FP16 Q8 Q4; do
                "$py" -u run.py run --split heldout --size "$size" --precision "$precision"
            done
        done
        ;;
esac
