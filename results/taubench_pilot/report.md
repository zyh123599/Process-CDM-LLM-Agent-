# tau-bench pilot — REAL trajectories (P1-2 end-to-end)

- source: tau-bench `historical_trajectories/` (gpt-4o, sonnet-35-new;
  retail + airline), converted by `process_cdm/scenarios/taubench.py`
- trajectories: 1960 | steps: 14285 | agents: 2
- step success rate: 0.887 | trajectory success rate: 0.601
- observed skills (K=6): env_observation, error_recovery, param_construction, planning, state_tracking, tool_selection
- embedding backend: tfidf-svd-v1 (placeholder; swap for a neural backend
  before paper runs)
- wall time: 206s

**Scope caveat**: 2 agents make the ability hierarchy degenerate — V2
cold-start is skipped and these numbers preview but do not decide the §3
kill lines (that needs the 10-agent pilot collection).

## CDM vs strongest baseline (AUC)

| experiment | process_cdm | best baseline | gap |
|---|---|---|---|
| V1_heldout_prediction | 0.9596 | gru_sequence 0.9655 | -0.0059 |
| V3_compositional_transfer | 0.9379 | gru_sequence 0.9220 | +0.0159 |

## θ profiles (full-data fit)

| skill | gpt-4o θ (±sd) | sonnet-35 θ (±sd) |
|---|---|---|
| env_observation | +2.45 (±0.28) | +3.95 (±0.33) |
| error_recovery | -0.29 (±0.62) | -0.78 (±0.69) |
| param_construction | +2.51 (±0.17) | +2.91 (±0.14) |
| planning | +6.70 (±1.48) | +6.93 (±1.47) |
| state_tracking | -4.93 (±0.19) | -5.40 (±0.19) |
| tool_selection | -1.32 (±0.17) | -0.55 (±0.17) |

See `identifiability.md` for coverage/collinearity caveats on these
profiles (tool_selection and param_construction co-occur on every step
here, so only their sum is identified).

## Full metric tables


#### V1_heldout_prediction  (n_test = 2874)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | 0.9596 | 0.0483 | 0.0229 | 0.1550 |
| global_sr | 0.5445 | 0.1023 | 0.0028 | 0.3576 |
| tasktype_sr | 0.6336 | 0.1004 | 0.0063 | 0.3484 |
| linucb_ridge | 0.8984 | 0.0649 | 0.0152 | 0.2597 |
| contextual_logistic | 0.9175 | 0.0626 | 0.0125 | 0.2057 |
| embedding_match | 0.7464 | 0.0941 | 0.0361 | 0.3208 |
| gru_sequence | **0.9655** | 0.0434 | 0.0096 | 0.1399 |

#### V3_compositional_transfer  (n_test = 3619)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | **0.9379** | 0.0706 | 0.0609 | 0.2134 |
| global_sr | 0.5481 | 0.0998 | 0.0007 | 0.3507 |
| tasktype_sr | 0.5481 | 0.0998 | 0.0007 | 0.3507 |
| linucb_ridge | 0.9084 | 0.0624 | 0.0204 | 0.2481 |
| contextual_logistic | 0.9214 | 0.0606 | 0.0177 | 0.1985 |
| embedding_match | 0.7466 | 0.0922 | 0.0347 | 0.3154 |
| gru_sequence | 0.9220 | 0.0941 | 0.0883 | 0.4095 |