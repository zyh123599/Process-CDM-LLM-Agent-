#!/usr/bin/env bash
# One-off continuation of the P0-3 result refresh, safe to run detached
# (nohup setsid). Only the pieces missing as of 2026-07-07 midday:
# full seeds 3-4, all 7 full ablations, pilot seeds 1-2 + 4 pilot
# ablations, aggregation, full-preset sample-efficiency curve, and the
# tau-bench real-data pilot (P1-2). Each run writes its own results dir,
# so re-running this script after an interruption only redoes incomplete
# pieces if you delete their directories first.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
log() { printf '\n=== [%s] %s ===\n' "$(date +%H:%M:%S)" "$*"; }

for s in 3 4; do
  log "full seed $s"
  $PY scripts/run_pilot.py --preset full --seed $s --out results/full_seed_$s
done
for abl in no_testlet no_cascade no_embedding no_env no_covariates no_hierarchy no_slip_guess; do
  log "full ablation $abl"
  $PY scripts/run_pilot.py --preset full --ablation "$abl"
done
for s in 1 2; do
  log "pilot seed $s"
  $PY scripts/run_pilot.py --preset pilot --seed $s --out results/pilot_seed_$s
done
for abl in no_testlet no_cascade no_embedding no_hierarchy; do
  log "pilot ablation $abl"
  $PY scripts/run_pilot.py --preset pilot --ablation "$abl"
done
log "aggregate"
$PY scripts/aggregate_results.py
log "sample efficiency (full preset)"
$PY scripts/sample_efficiency.py --preset full
log "tau-bench real-data pilot (P1-2)"
$PY scripts/taubench_pilot.py
log "ALL DONE"
