#!/usr/bin/env bash
# Full death-certificate run, detachable (setsid nohup). Chains: eval ->
# sample-efficiency (using the grid-selected GRU config from eval) ->
# verdict/report. Idempotent per output file.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
log() { printf '\n=== [%s] %s ===\n' "$(date +%H:%M:%S)" "$*"; }

log "eval (V1/V3, all methods, clustered bootstrap)"
$PY scripts/death_certificate_eval.py --svi-steps 3000

log "extract grid-selected GRU config"
CFG=$($PY -c "import json;print(json.dumps(json.load(open('results/death_certificate/eval.json'))['V1']['meta']['gru']['best_cfg']))")
echo "GRU config: $CFG"

log "sample efficiency (L1, 3 seeds, trajectory subsampling)"
$PY scripts/death_certificate_sample_eff.py --svi-steps 3000 --gru-cfg "$CFG"

log "verdict + report"
$PY scripts/death_certificate_report.py

log "ALL DONE"
