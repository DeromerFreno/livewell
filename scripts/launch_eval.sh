#!/usr/bin/env bash
set -euo pipefail
CONFIG="${1:-configs/experiment/main.yaml}"
python -m livewell.panel steer --config "${CONFIG}" --seed 1
python -m livewell.panel ablate --config "${CONFIG}" --seed 1
if [[ -n "${COHORT_RECORDS:-}" ]]; then
    python -m livewell.panel correlate --config "${CONFIG}" --records "${COHORT_RECORDS}"
else
    echo "Cohort analysis skipped: set COHORT_RECORDS to a simulated records JSON file." >&2
fi
