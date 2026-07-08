# θ identifiability report

- observations: 14285 steps, 2 agents, K=6 skills
- Q-gram condition number: **10882242540559128.0**
  (rule of thumb: > 30 = worrying collinearity)

## Per-skill coverage

| skill | obs | % steps | agents | sole-skill obs | θ r |
|---|---|---|---|---|---|
| env_observation | 10608 | 74.3% | 2 | 0 | — |
| error_recovery | 288 | 2.0% | 2 | 0 | — |
| param_construction | 13896 | 97.3% | 2 | 239 | — |
| planning | 389 | 2.7% | 2 | 389 | — |
| state_tracking | 3045 | 21.3% | 2 | 0 | — |
| tool_selection | 13653 | 95.6% | 2 | 0 | — |

## Q column correlation (over observed steps)

| | env_observat | error_recove | param_constr | planning | state_tracki | tool_selecti |
|---|---|---|---|---|---|---|
| env_observat | +1.00 | -0.13 | +0.28 | -0.28 | -0.88 | +0.37 |
| error_recove | -0.13 | +1.00 | +0.02 | -0.02 | +0.15 | +0.02 |
| param_constr | +0.28 | +0.02 | +1.00 | -1.00 | +0.09 | +0.78 |
| planning | -0.28 | -0.02 | -1.00 | +1.00 | -0.09 | -0.78 |
| state_tracki | -0.88 | +0.15 | +0.09 | -0.09 | +1.00 | +0.11 |
| tool_selecti | +0.37 | +0.02 | +0.78 | -0.78 | +0.11 | +1.00 |

## Recommendations

- **merge candidate**: `env_observation` + `state_tracking` (col corr -0.88) — either merge, or add step templates that load on exactly one of the two.
- **merge candidate**: `param_construction` + `planning` (col corr -1.00) — either merge, or add step templates that load on exactly one of the two.
- `env_observation` — collinearity: sole-skill steps 0/10608 — identified mostly through co-occurring skills.
- `error_recovery` — coverage: only 288 obs (2.0% of steps).
- `error_recovery` — collinearity: sole-skill steps 0/288 — identified mostly through co-occurring skills.
- `param_construction` — collinearity: sole-skill steps 239/13896 — identified mostly through co-occurring skills.
- `planning` — coverage: only 389 obs (2.7% of steps).
- `state_tracking` — collinearity: sole-skill steps 0/3045 — identified mostly through co-occurring skills.
- `tool_selection` — collinearity: sole-skill steps 0/13653 — identified mostly through co-occurring skills.

Any taxonomy change (merging skills, adding templates) must re-run the
kill-line experiments of execution doc §3 before being adopted.
