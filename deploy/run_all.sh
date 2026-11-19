#!/usr/bin/env bash
# run_all.sh -- launch N shards in parallel, wait, then merge.
# Usage: bash deploy/run_all.sh [NSHARDS] [OUTDIR]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${HERE}/.." && pwd)"
NSHARDS="${1:-32}"
OUTDIR="${2:-${HERE}/results}"
mkdir -p "${OUTDIR}"
cd "${ROOT}"

echo "[run_all] launching ${NSHARDS} shards -> ${OUTDIR}"
pids=()
for ((i = 0; i < NSHARDS; i++)); do
  python3 "${HERE}/run_matrix.py" --shard "${i}" --shards "${NSHARDS}" \
      --outdir "${OUTDIR}" > "${OUTDIR}/shard_${i}.log" 2>&1 &
  pids+=("$!")
done
fail=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then fail=1; fi
done
if [[ "${fail}" -ne 0 ]]; then
  echo "[run_all] WARNING: at least one shard reported a failure; check logs"
fi
python3 "${HERE}/merge_results.py" --indir "${OUTDIR}" \
    --outdir "${OUTDIR}_merged"
echo "[run_all] done -> ${OUTDIR}_merged"
