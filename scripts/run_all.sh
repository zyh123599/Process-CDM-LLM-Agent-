#!/usr/bin/env bash
# One-shot synthetic-validation runbook: population -> main experiments ->
# V5 ablations -> seed stability -> aggregation. Idempotent; safe to re-run.
#
# Usage:
#   bash scripts/run_all.sh                 # PRESET=full, seeds 0-4, all ablations
#   PRESET=pilot SEEDS="0 1 2" bash scripts/run_all.sh
#   ABLATIONS="no_testlet no_cascade" bash scripts/run_all.sh
#
# Env knobs (with defaults):
#   PRESET=full
#   SEEDS="0 1 2 3 4"
#   ABLATIONS="no_testlet no_cascade no_embedding no_env no_covariates no_hierarchy no_slip_guess"
set -euo pipefail
cd "$(dirname "$0")/.."

PRESET="${PRESET:-full}"
SEEDS="${SEEDS:-0 1 2 3 4}"
ABLATIONS="${ABLATIONS:-no_testlet no_cascade no_embedding no_env no_covariates no_hierarchy no_slip_guess}"
PY="${PYTHON:-python3}"

# use the local venv if present and not already active
if [[ -z "${VIRTUAL_ENV:-}" && -f .venv/bin/activate ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

log() { printf '\n=== [%s] %s ===\n' "$(date +%H:%M:%S)" "$*"; }
timed() { local t0 t1; t0=$(date +%s); "$@"; t1=$(date +%s); printf '    (%ds)\n' "$((t1 - t0))"; }

log "sanity: pytest"
timed "$PY" -m pytest -q

log "M1 population manifest"
timed "$PY" scripts/build_population.py

log "main experiment  (preset=$PRESET, seed 0 -> results/synthetic_$PRESET)"
timed "$PY" scripts/run_pilot.py --preset "$PRESET"

for s in $SEEDS; do
  [[ "$s" == "0" ]] && continue   # seed 0 already produced synthetic_$PRESET
  log "seed stability  (preset=$PRESET, seed=$s -> results/${PRESET}_seed_$s)"
  timed "$PY" scripts/run_pilot.py --preset "$PRESET" --seed "$s" --out "results/${PRESET}_seed_$s"
done

for abl in $ABLATIONS; do
  log "V5 ablation  (preset=$PRESET, --ablation $abl)"
  timed "$PY" scripts/run_pilot.py --preset "$PRESET" --ablation "$abl"
done

log "aggregate -> results/summary.md"
timed "$PY" scripts/aggregate_results.py

log "DONE. See results/summary.md and results/*/report.md"
