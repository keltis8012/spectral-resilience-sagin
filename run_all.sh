#!/usr/bin/env bash
# run_all.sh -- reproduce the numerical results of the manuscript.
# Usage: bash run_all.sh [--skip-figures]
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

LOG="outputs/core/log_runall.txt"
mkdir -p outputs/core
: > "$LOG"

run () {
  echo "[run_all] python $*" | tee -a "$LOG"
  python "$@" 2>&1 | tee -a "$LOG"
}

# core theory pipeline
run scripts/run_core.py
run scripts/verify_core.py

# certification, decision and capacity experiments
run apps/e6_certification.py
run apps/e7_decision.py
run apps/e7_curves_fixed.py
run apps/e7_restricted_check.py
run apps/e7_saturation_finalize.py
run apps/e8_capacity_threats.py

# baseline audit and ordering statistics
run baselines/build_graphs.py
run baselines/run_axioms.py
run baselines/run_metrics.py
run baselines/run_tau.py
run baselines/run_epochs.py
run baselines/run_witness.py

if [ "${1:-}" != "--skip-figures" ]; then
  run scripts/make_figures_core.py
  run apps/figs_apps.py
  run baselines/make_fig_f6.py
  run apps/make_tables.py
fi

echo "[run_all] done; log in $LOG" | tee -a "$LOG"
