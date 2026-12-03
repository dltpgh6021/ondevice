#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p work
exec 9>work/setup.lock
flock -n 9 || { echo "Setup is running"; exit 1; }
repo=work/secondchance
rev=15425f09bd72b43b53c6d44d7c8f159be82680a4
if [[ ! -d "$repo/.git" ]]; then
    git clone https://github.com/atahandokme/secondchance.git "$repo"
    git -C "$repo" checkout --detach "$rev"
fi
[[ "$(git -C "$repo" rev-parse HEAD)" == "$rev" ]] || { echo "Unexpected SecondChance revision"; exit 1; }
python_bin="${PYTHON_BIN:-python3}"
"$python_bin" -c 'import sys; assert sys.version_info >= (3,10), "Python 3.10+ required"'
[[ -x work/venv/bin/python ]] || "$python_bin" -m venv work/venv
# Only BFCL's local executable backends and math functions are used.
work/venv/bin/python -m pip install --no-deps 'bfcl-eval==2026.3.23' 'mpmath==1.3.0'
work/venv/bin/python run.py check
