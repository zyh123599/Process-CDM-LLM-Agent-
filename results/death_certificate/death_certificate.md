# DEAD-measurement — Process-CDM death certificate (τ-bench, L1 labels)

> Verdict is the first word above, per the pre-registered gate mapping
> (`docs/death_certificate_gates.md`). Label rules pre-registered at
> 2026-07-08T02:50:19+00:00 (`docs/step_label_v2.md`), before any model evaluation.

## 1. Verdict and gates

**DEAD-measurement**

Gate A — signal decompression (all required):
- **A1** L1 positive rate 0.4412 ∈ [0.25, 0.75] → **PASS**
- **A2** V1 best-method AUC 0.9535 ≤ 0.92 → **FAIL**
- **A3** V1 AUC spread (max−min) 0.4529 ≥ 0.02 → **PASS**
- **Gate A = FAIL**

Gate B — structural advantage (either):
- **B1** V1 gap -0.0454 ≥ +0.02 AND CI_lo -0.0550 > 0 → **FAIL**
- **B2** V3 gap -0.0090 ≥ +0.03 AND CI_lo -0.0238 > 0 AND V1→V3 widening (-0.0090 > -0.0454) → **FAIL**
- **Gate B = FAIL**

Gate C — sample efficiency (the lone survivable selling point):
- **C1** CDM@20% (0.8715) ≥ GRU@100% (0.9505) − 0.005 → **FAIL**
- **Gate C = FAIL**

## 2. Label redefinition and distribution

Rules verbatim in `docs/step_label_v2.md` (L1 strict binary, L2 4-level
ordinal, built only from `info.task.actions` oracle sequences).

| label | positive rate / distribution |
|---|---|
| L0 (v1, no-error) | 0.9623 |
| **L1 (strict binary)** | **0.4412** |
| L2 (4-level) | {0: 0.038, 1: 0.460, 2: 0.061, 3: 0.441} |

L1 fell inside [0.25, 0.75] on first measurement → the one-time balance
calibration was NOT used. Data: 14285 steps, 1960
trajectories, 2 agents, K=6 observed
skills (env_observation, error_recovery, param_construction, planning, state_tracking, tool_selection).

## 3. All-methods × V1/V3 (L1), clustered bootstrap CIs

Gaps = CDM − best baseline, 95% CI from 1000 trajectory-clustered
bootstrap resamples (whole trajectories resampled — steps within a
trajectory are correlated, so naive bootstrap would overstate precision).

### V1 held-out steps (n_test = 2874)

| method | AUC |
|---|---|
| gru_sequence (best baseline) | 0.9535 |
| process_cdm ★CDM | 0.9081 |
| contextual_logistic | 0.8148 |
| linucb_ridge | 0.8131 |
| embedding_match | 0.6795 |
| tasktype_sr | 0.6207 |
| global_sr | 0.5005 |

- CDM − best baseline (**gru_sequence**): **-0.0454**
  95% CI [-0.0550, -0.0363]

### V3 compositional transfer (held-out ['airline_update', 'retail_exchange'], n_test = 3619)

| method | AUC |
|---|---|
| gru_sequence (best baseline) | 0.8525 |
| process_cdm ★CDM | 0.8435 |
| contextual_logistic | 0.7890 |
| linucb_ridge | 0.7874 |
| embedding_match | 0.5955 |
| global_sr | 0.4897 |
| tasktype_sr | 0.4897 |

- CDM − best baseline (**gru_sequence**): **-0.0090**
  95% CI [-0.0238, +0.0064]

## 4. Real-data sample efficiency (L1)

| training steps | CDM AUC | GRU AUC |
|---|---|---|
| 1152 (10%) | 0.8563 ± 0.0151 | 0.9105 ± 0.0072 |
| 2333 (20%) | 0.8715 ± 0.0066 | 0.9229 ± 0.0038 |
| 4627 (40%) | 0.8845 ± 0.0001 | 0.9341 ± 0.0046 |
| 7964 (70%) | 0.8882 ± 0.0147 | 0.9431 ± 0.0015 |
| 11411 (100%) | 0.8979 ± 0.0150 | 0.9505 ± 0.0009 |

CDM@20% = 0.8715, GRU@100% = 0.9505. See `sample_eff.png`.

## 5. What this certificate covers / does not cover

**Covers**: step-level predictive signal and CDM's relative advantage on
τ-bench, single-scenario, 2-agent, under information-dense programmatic
labels; the predictive-advantage ceiling (established separately on the
synthetic 80-agent ideal-specification world: full-preset V1 gap vs the
GRU-inclusive best baseline +0.0092 ± 0.0028).

**Does NOT cover**: cold-start value (V2) and θ identifiability under a
10-agent multi-scenario population — untested here (2 agents make the
ability hierarchy degenerate). Whether pursuing them is worth the
collection cost is precisely what this verdict decides.

## 6. Post-mortem

1. **τ-bench programmatic step-label information ceiling**: the v1 no-error label saturates at 0.962 positive; the oracle-advance label L1 rebalances it to 0.441, yet the best method still reaches 0.9535 on V1 (A2 threshold 0.92, FAILED). The high AUC is therefore NOT a class-imbalance artifact (L1 is balanced) — 'does this step advance the oracle' is decided by shallow trajectory features (position, tool kind, prev_fail) a sequence model reads directly. Programmatic labels on this benchmark do not expose a signal that requires a latent process-skill profile to explain (H1's premise).
2. **CDM has no predictive edge, and A being moot does not rescue it**: even setting Gate A aside, CDM loses outright — V1 gap -0.0454 (CI [-0.0550,-0.0363], entirely below 0), V3 gap -0.0090 (CI [-0.0238,+0.0064], straddling 0). The hierarchical skill-profile constraints are a handicap, not an advantage, against a free GRU on this shallow real signal.
3. **The sample-efficiency story inverts on real data**: CDM@20% 0.8715 vs GRU@100% 0.9505 — CDM at full data (0.8979) still trails GRU at 10% data (0.9105). The synthetic ~5x-data claim does NOT hold; Gate C FAILED. Consistent with the attribution appendix (synthetic gap ~ -0.0125·log(n), r=-0.967, extrapolating to 0 near 28k steps): CDM's synthetic edge was small-sample regularization, which real data volume dissolves.
4. **Methodology lesson for reuse**: synthetic validation under a perfectly-specified generator systematically flatters the structured model — it recovered a +0.077 edge that collapsed to +0.009 once a strong neural baseline was added, then to a deficit on real data. Only real trajectories + a strong sequence baseline + pre-registered gates falsified it. Any successor should treat 'wins on synthetic data it also generated' as near-zero evidence.

## Appendix — fairness budget & environment

- CDM fits: 6 (3 SVI restarts per split, best final ELBO).
- GRU fits: 22 (8-config grid + 3-seed best-config rerun per split).
- LLM-direct excluded: API proxy returns HTTP 403.
- Environment: Python 3.12.7, jax 0.10.2, numpyro 0.21.0, scikit-learn 1.9.0, global seed 0.
- Eval wall time: 994s.
