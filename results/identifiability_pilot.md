# θ identifiability report

- observations: 4023 steps, 10 agents, K=10 skills
- Q-gram condition number: **7.3**
  (rule of thumb: > 30 = worrying collinearity)

## Per-skill coverage

| skill | obs | % steps | agents | sole-skill obs | θ r |
|---|---|---|---|---|---|
| req_understanding | 886 | 22.0% | 10 | 512 | — |
| planning | 374 | 9.3% | 10 | 0 | — |
| tool_selection | 452 | 11.2% | 10 | 452 | — |
| param_construction | 458 | 11.4% | 10 | 380 | — |
| env_observation | 996 | 24.8% | 10 | 304 | — |
| state_tracking | 437 | 10.9% | 10 | 0 | — |
| code_editing | 727 | 18.1% | 10 | 317 | — |
| testing_verification | 454 | 11.3% | 10 | 296 | — |
| error_recovery | 271 | 6.7% | 10 | 0 | — |
| long_memory | 413 | 10.3% | 10 | 317 | — |

## Q column correlation (over observed steps)

| | req_understa | planning | tool_selecti | param_constr | env_observat | state_tracki | code_editing | testing_veri | error_recove | long_memory |
|---|---|---|---|---|---|---|---|---|---|---|
| req_understa | +1.00 | +0.60 | -0.19 | -0.19 | -0.30 | -0.19 | -0.25 | -0.19 | -0.14 | -0.18 |
| planning | +0.60 | +1.00 | -0.11 | -0.11 | -0.18 | -0.11 | -0.15 | -0.11 | -0.09 | -0.11 |
| tool_selecti | -0.19 | -0.11 | +1.00 | -0.13 | -0.20 | -0.12 | -0.17 | -0.13 | -0.10 | -0.12 |
| param_constr | -0.19 | -0.11 | -0.13 | +1.00 | -0.21 | -0.13 | -0.17 | -0.13 | +0.15 | -0.12 |
| env_observat | -0.30 | -0.18 | -0.20 | -0.21 | +1.00 | +0.14 | +0.27 | -0.20 | +0.18 | -0.19 |
| state_tracki | -0.19 | -0.11 | -0.12 | -0.13 | +0.14 | +1.00 | -0.16 | +0.27 | -0.09 | +0.13 |
| code_editing | -0.25 | -0.15 | -0.17 | -0.17 | +0.27 | -0.16 | +1.00 | -0.17 | -0.01 | -0.16 |
| testing_veri | -0.19 | -0.11 | -0.13 | -0.13 | -0.20 | +0.27 | -0.17 | +1.00 | -0.10 | -0.12 |
| error_recove | -0.14 | -0.09 | -0.10 | +0.15 | +0.18 | -0.09 | -0.01 | -0.10 | +1.00 | -0.09 |
| long_memory | -0.18 | -0.11 | -0.12 | -0.12 | -0.19 | +0.13 | -0.16 | -0.12 | -0.09 | +1.00 |

## Recommendations

- `planning` — collinearity: sole-skill steps 0/374 — identified mostly through co-occurring skills.
- `state_tracking` — collinearity: sole-skill steps 0/437 — identified mostly through co-occurring skills.
- `error_recovery` — collinearity: sole-skill steps 0/271 — identified mostly through co-occurring skills.

Any taxonomy change (merging skills, adding templates) must re-run the
kill-line experiments of execution doc §3 before being adopted.
