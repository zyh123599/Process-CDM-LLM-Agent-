# Synthetic pilot report — preset `full`, ablation `none`

**What this is**: parameter-recovery / pipeline validation on synthetic
trajectories with known ground truth (cascade, testlet, non-static item
difficulty and early termination all ON). It validates the M4 inference
machinery and the V1–V3 experiment pipeline **before** real trajectory
collection. It is *not* evidence about real agents.

- agents: 80 | trajectories: 5120 | steps: 29981
- overall step success rate: 0.404
- model config: `ModelConfig(use_hierarchy=True, use_agent_covariates=True, use_embedding_items=True, use_env_covariates=True, use_testlet=True, use_cascade=True, use_slip_guess=True, svi_steps=5000, learning_rate=0.02, n_posterior_samples=200, seed=1)`
- wall time: 199s

## Headline: CDM vs strongest baseline (AUC)

| experiment | process_cdm | best baseline | gap |
|---|---|---|---|
| V1_heldout_prediction | 0.7272 | contextual_logistic 0.6372 | +0.0900 |
| V2_coldstart_n0 | 0.7230 | embedding_match 0.6763 | +0.0466 |
| V2_coldstart_n5 | 0.7242 | contextual_logistic 0.6032 | +0.1210 |
| V2_coldstart_n10 | 0.7256 | contextual_logistic 0.6158 | +0.1098 |
| V2_coldstart_n20 | 0.7285 | contextual_logistic 0.6307 | +0.0978 |
| V3_compositional_transfer | 0.7135 | contextual_logistic 0.6279 | +0.0856 |

Pre-registered criterion: CDM ≥ best baseline on V1 with the gap **widening**
on V2 (cold start) and V3 (unseen task types).

## Ground-truth profile recovery (V1 fit)

- mean per-skill Pearson r(theta_true, theta_est): **0.725**
  (min over skills: 0.606)

Cold-start recovery on new agents (V2 fits):

| trajectories kept per new agent | mean r on new agents |
|---|---|
| 0 | 0.499 |
| 5 | 0.521 |
| 10 | 0.556 |
| 20 | 0.593 |

## Full metric tables

#### V1_heldout_prediction  (n_test = 6019)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | **0.7272** | 0.2026 | 0.0082 | 0.5918 |
| global_sr | 0.5448 | 0.2386 | 0.0090 | 0.6701 |
| tasktype_sr | 0.5626 | 0.2387 | 0.0392 | 0.6705 |
| linucb_ridge | 0.6330 | 0.2295 | 0.0352 | 0.6574 |
| contextual_logistic | 0.6372 | 0.2277 | 0.0269 | 0.6475 |
| embedding_match | 0.6233 | 0.2295 | 0.0273 | 0.6509 |

#### V2_coldstart_n0  (n_test = 9167)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | **0.7230** | 0.2063 | 0.0163 | 0.5999 |
| global_sr | 0.5000 | 0.2425 | 0.0118 | 0.6780 |
| tasktype_sr | 0.5000 | 0.2425 | 0.0118 | 0.6780 |
| linucb_ridge | 0.6393 | 0.2293 | 0.0173 | 0.6511 |
| contextual_logistic | 0.6393 | 0.2291 | 0.0192 | 0.6502 |
| embedding_match | 0.6763 | 0.2266 | 0.0679 | 0.6446 |

#### V2_coldstart_n5  (n_test = 8472)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | **0.7242** | 0.2061 | 0.0181 | 0.5995 |
| global_sr | 0.5405 | 0.2463 | 0.0467 | 0.6872 |
| tasktype_sr | 0.5300 | 0.2520 | 0.0716 | 0.7014 |
| linucb_ridge | 0.5833 | 0.2700 | 0.1492 | 0.9738 |
| contextual_logistic | 0.6032 | 0.2456 | 0.0853 | 0.6921 |
| embedding_match | 0.5763 | 0.2667 | 0.1470 | 0.7678 |

#### V2_coldstart_n10  (n_test = 7779)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | **0.7256** | 0.2059 | 0.0195 | 0.5990 |
| global_sr | 0.5405 | 0.2447 | 0.0476 | 0.6831 |
| tasktype_sr | 0.5262 | 0.2574 | 0.0908 | 0.7158 |
| linucb_ridge | 0.6020 | 0.2533 | 0.1044 | 0.8347 |
| contextual_logistic | 0.6158 | 0.2399 | 0.0637 | 0.6783 |
| embedding_match | 0.5894 | 0.2546 | 0.1178 | 0.7170 |

#### V2_coldstart_n20  (n_test = 6328)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | **0.7285** | 0.2048 | 0.0184 | 0.5964 |
| global_sr | 0.5413 | 0.2425 | 0.0205 | 0.6780 |
| tasktype_sr | 0.5292 | 0.2546 | 0.0806 | 0.7089 |
| linucb_ridge | 0.6225 | 0.2374 | 0.0628 | 0.6987 |
| contextual_logistic | 0.6307 | 0.2328 | 0.0423 | 0.6596 |
| embedding_match | 0.6053 | 0.2405 | 0.0667 | 0.6763 |

#### V3_compositional_transfer  (n_test = 7662)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | **0.7135** | 0.2102 | 0.0173 | 0.6086 |
| global_sr | 0.5439 | 0.2424 | 0.0184 | 0.6780 |
| tasktype_sr | 0.5439 | 0.2424 | 0.0184 | 0.6780 |
| linucb_ridge | 0.6244 | 0.2360 | 0.0453 | 0.6732 |
| contextual_logistic | 0.6279 | 0.2342 | 0.0395 | 0.6621 |
| embedding_match | 0.6101 | 0.2366 | 0.0521 | 0.6670 |
