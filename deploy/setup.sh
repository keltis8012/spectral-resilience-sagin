#!/usr/bin/env bash
# setup.sh -- dependency installation for the RESS-v3 PROFILE full matrix.
# No CUDA / no GPU is required; everything is CPU numpy/scipy/networkx/sgp4.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${HERE}/.." && pwd)"

echo "[setup] python: $(python3 --version)"
python3 -m pip install --upgrade pip
python3 -m pip install -r "${HERE}/requirements.txt"

echo "[setup] sanity check"
python3 - <<'PY'
import numpy, scipy, networkx, sgp4
from sgp4.api import Satrec
print("numpy", numpy.__version__, "scipy", scipy.__version__,
      "networkx", networkx.__version__, "sgp4", sgp4.__version__ if hasattr(sgp4,'__version__') else '?')
PY
python3 - <<'PY'
import os, sys
root = os.environ.get("PROFILE_ROOT", os.getcwd())
tle = os.path.join(root, "tle")
n = len([f for f in os.listdir(tle) if f.endswith(".tle")]) if os.path.isdir(tle) else 0
print("TLE files found:", n, "->", tle)
assert n >= 19, "expected the 19 TLE snapshots in ./tle"
PY
echo "[setup] done"
