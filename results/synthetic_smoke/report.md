# Synthetic pilot report — preset `smoke`, ablation `none`

**What this is**: parameter-recovery / pipeline validation on synthetic
trajectories with known ground truth (cascade, testlet, non-static item
difficulty and early termination all ON). It validates the M4 inference
machinery and the V1–V3 experiment pipeline **before** real trajectory
collection. It is *not* evidence about real agents.

- agents: 6 | trajectories: 144 | steps: 822
- overall step success rate: 0.421
- model config: `ModelConfig(use_hierarchy=True, use_agent_covariates=True, use_embedding_items=True, use_env_covariates=True, use_testlet=True, use_cascade=True, use_slip_guess=True, svi_steps=600, learning_rate=0.02, n_posterior_samples=200, seed=0)`
- wall time: 101s

## Headline: CDM vs strongest baseline (AUC)

| experiment | process_cdm | best baseline | gap |
|---|---|---|---|
| V1_heldout_prediction | 0.6948 | embedding_match 0.6610 | +0.0337 |
| V2_coldstart_n0 | 0.6215 | linucb_ridge 0.6022 | +0.0193 |
| V2_coldstart_n5 | 0.6110 | contextual_logistic 0.5962 | +0.0148 |
| V2_coldstart_n10 | 0.6212 | tasktype_sr 0.6180 | +0.0032 |
| V2_coldstart_n20 | 0.6674 | embedding_match 0.7063 | -0.0389 |
| V3_compositional_transfer | 0.5998 | embedding_match 0.6450 | -0.0452 |

Pre-registered criterion: CDM ≥ best baseline on V1 with the gap **widening**
on V2 (cold start) and V3 (unseen task types).

## Ground-truth profile recovery (V1 fit)

- mean per-skill Pearson r(theta_true, theta_est): **0.504**
  (min over skills: -0.012)

Cold-start recovery on new agents (V2 fits):

| trajectories kept per new agent | mean r on new agents |
|---|---|
| 0 | 0.200 |
| 5 | 0.200 |
| 10 | 0.600 |
| 20 | 0.200 |

## Full metric tables

#### V1_heldout_prediction  (n_test = 162)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | **0.6948** | 0.2194 | 0.0524 | 0.6305 |
| global_sr | 0.6097 | 0.2372 | 0.0297 | 0.6670 |
| tasktype_sr | 0.6129 | 0.2437 | 0.0989 | 0.6812 |
| linucb_ridge | 0.6340 | 0.2355 | 0.0922 | 0.7967 |
| contextual_logistic | 0.6488 | 0.2314 | 0.0991 | 0.6627 |
| embedding_match | 0.6610 | 0.2278 | 0.0682 | 0.6470 |

#### V2_coldstart_n0  (n_test = 281)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | **0.6215** | 0.2352 | 0.0453 | 0.6629 |
| global_sr | 0.5000 | 0.2454 | 0.0144 | 0.6839 |
| tasktype_sr | 0.5000 | 0.2454 | 0.0144 | 0.6839 |
| linucb_ridge | 0.6022 | 0.2369 | 0.0585 | 0.6637 |
| contextual_logistic | 0.5954 | 0.2406 | 0.0668 | 0.6730 |
| embedding_match | 0.5839 | 0.2405 | 0.0496 | 0.6739 |

#### V2_coldstart_n5  (n_test = 224)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | **0.6110** | 0.2387 | 0.0610 | 0.6707 |
| global_sr | 0.5638 | 0.2489 | 0.0886 | 0.6926 |
| tasktype_sr | 0.5357 | 0.2617 | 0.1416 | 0.7228 |
| linucb_ridge | 0.5787 | 0.2925 | 0.2142 | 1.1247 |
| contextual_logistic | 0.5962 | 0.2600 | 0.1443 | 0.7201 |
| embedding_match | 0.5851 | 0.2768 | 0.1832 | 0.7845 |

#### V2_coldstart_n10  (n_test = 168)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | **0.6212** | 0.2399 | 0.0609 | 0.6725 |
| global_sr | 0.5329 | 0.2673 | 0.1310 | 0.7371 |
| tasktype_sr | 0.6180 | 0.2469 | 0.1386 | 0.6879 |
| linucb_ridge | 0.5839 | 0.2712 | 0.1491 | 1.0184 |
| contextual_logistic | 0.5873 | 0.2631 | 0.1402 | 0.7404 |
| embedding_match | 0.5335 | 0.2966 | 0.2047 | 0.8409 |

#### V2_coldstart_n20  (n_test = 60)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | 0.6674 | 0.2579 | 0.2197 | 0.7101 |
| global_sr | 0.6200 | 0.2694 | 0.1952 | 0.7340 |
| tasktype_sr | 0.6417 | 0.2424 | 0.1145 | 0.6777 |
| linucb_ridge | 0.6491 | 0.2558 | 0.2353 | 0.7022 |
| contextual_logistic | 0.6389 | 0.2627 | 0.2264 | 0.7201 |
| embedding_match | **0.7063** | 0.2638 | 0.2263 | 0.7241 |

#### V3_compositional_transfer  (n_test = 201)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | 0.5998 | 0.2420 | 0.1069 | 0.6772 |
| global_sr | 0.5853 | 0.2387 | 0.0835 | 0.6695 |
| tasktype_sr | 0.5853 | 0.2387 | 0.0835 | 0.6695 |
| linucb_ridge | 0.6050 | 0.2648 | 0.1587 | 0.9682 |
| contextual_logistic | 0.6043 | 0.2576 | 0.1512 | 0.7209 |
| embedding_match | **0.6450** | 0.2345 | 0.0811 | 0.6595 |
