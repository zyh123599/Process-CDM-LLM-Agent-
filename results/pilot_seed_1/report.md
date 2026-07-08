# Synthetic pilot report — preset `pilot`, ablation `none`

**What this is**: parameter-recovery / pipeline validation on synthetic
trajectories with known ground truth (cascade, testlet, non-static item
difficulty and early termination all ON). It validates the M4 inference
machinery and the V1–V3 experiment pipeline **before** real trajectory
collection. It is *not* evidence about real agents.

- agents: 10 | trajectories: 640 | steps: 3876
- overall step success rate: 0.455
- model config: `ModelConfig(use_hierarchy=True, use_agent_covariates=True, use_embedding_items=True, use_env_covariates=True, use_testlet=True, use_cascade=True, use_slip_guess=True, svi_steps=3000, learning_rate=0.02, n_posterior_samples=200, seed=1)`
- wall time: 134s

## Headline: CDM vs strongest baseline (AUC)

| experiment | process_cdm | best baseline | gap |
|---|---|---|---|
| V1_heldout_prediction | 0.6883 | gru_sequence 0.6753 | +0.0130 |
| V2_coldstart_n0 | 0.7028 | gru_sequence 0.6903 | +0.0125 |
| V2_coldstart_n5 | 0.7031 | gru_sequence 0.6642 | +0.0389 |
| V2_coldstart_n10 | 0.7026 | gru_sequence 0.6822 | +0.0204 |
| V2_coldstart_n20 | 0.6920 | gru_sequence 0.6587 | +0.0334 |
| V3_compositional_transfer | 0.6997 | gru_sequence 0.6767 | +0.0230 |

Pre-registered criterion: CDM ≥ best baseline on V1 with the gap **widening**
on V2 (cold start) and V3 (unseen task types).

## Ground-truth profile recovery (V1 fit)

- mean per-skill Pearson r(theta_true, theta_est): **0.603**
  (min over skills: 0.017)

Cold-start recovery on new agents (V2 fits):

| trajectories kept per new agent | mean r on new agents |
|---|---|
| 0 | 0.039 |
| 5 | -0.037 |
| 10 | 0.069 |
| 20 | 0.165 |

## Full metric tables

#### V1_heldout_prediction  (n_test = 789)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | **0.6883** | 0.2225 | 0.0343 | 0.6349 |
| global_sr | 0.5400 | 0.2474 | 0.0201 | 0.6879 |
| tasktype_sr | 0.5600 | 0.2476 | 0.0380 | 0.6889 |
| linucb_ridge | 0.6314 | 0.2370 | 0.0436 | 0.6667 |
| contextual_logistic | 0.6329 | 0.2367 | 0.0481 | 0.6657 |
| embedding_match | 0.6001 | 0.2407 | 0.0498 | 0.6738 |
| gru_sequence | 0.6753 | 0.2288 | 0.0571 | 0.6522 |

#### V2_coldstart_n0  (n_test = 1216)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | **0.7028** | 0.2214 | 0.0471 | 0.6333 |
| global_sr | 0.5000 | 0.2522 | 0.0486 | 0.6976 |
| tasktype_sr | 0.5000 | 0.2522 | 0.0486 | 0.6976 |
| linucb_ridge | 0.6498 | 0.2372 | 0.0593 | 0.6674 |
| contextual_logistic | 0.6498 | 0.2372 | 0.0593 | 0.6671 |
| embedding_match | 0.6411 | 0.2419 | 0.0725 | 0.6765 |
| gru_sequence | 0.6903 | 0.2236 | 0.0405 | 0.6378 |

#### V2_coldstart_n5  (n_test = 1129)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | **0.7031** | 0.2202 | 0.0360 | 0.6307 |
| global_sr | 0.4772 | 0.2529 | 0.0409 | 0.6991 |
| tasktype_sr | 0.4758 | 0.2671 | 0.0910 | 0.7318 |
| linucb_ridge | 0.6216 | 0.2504 | 0.0763 | 0.8168 |
| contextual_logistic | 0.6304 | 0.2391 | 0.0451 | 0.6727 |
| embedding_match | 0.6347 | 0.2392 | 0.0406 | 0.6712 |
| gru_sequence | 0.6642 | 0.2328 | 0.0443 | 0.6579 |

#### V2_coldstart_n10  (n_test = 1027)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | **0.7026** | 0.2195 | 0.0252 | 0.6290 |
| global_sr | 0.5452 | 0.2510 | 0.0547 | 0.6951 |
| tasktype_sr | 0.5208 | 0.2689 | 0.1109 | 0.7367 |
| linucb_ridge | 0.6200 | 0.2534 | 0.0976 | 0.8132 |
| contextual_logistic | 0.6319 | 0.2426 | 0.0575 | 0.6830 |
| embedding_match | 0.6381 | 0.2377 | 0.0349 | 0.6681 |
| gru_sequence | 0.6822 | 0.2257 | 0.0412 | 0.6427 |

#### V2_coldstart_n20  (n_test = 831)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | **0.6920** | 0.2222 | 0.0184 | 0.6350 |
| global_sr | 0.5537 | 0.2485 | 0.0242 | 0.6902 |
| tasktype_sr | 0.4868 | 0.2731 | 0.1100 | 0.7461 |
| linucb_ridge | 0.6175 | 0.2480 | 0.0845 | 0.7139 |
| contextual_logistic | 0.6231 | 0.2438 | 0.0697 | 0.6840 |
| embedding_match | 0.6344 | 0.2386 | 0.0583 | 0.6700 |
| gru_sequence | 0.6587 | 0.2329 | 0.0375 | 0.6582 |

#### V3_compositional_transfer  (n_test = 948)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | **0.6997** | 0.2157 | 0.0247 | 0.6207 |
| global_sr | 0.5432 | 0.2455 | 0.0416 | 0.6842 |
| tasktype_sr | 0.5432 | 0.2455 | 0.0416 | 0.6842 |
| linucb_ridge | 0.6262 | 0.2386 | 0.0817 | 0.6758 |
| contextual_logistic | 0.6289 | 0.2364 | 0.0721 | 0.6673 |
| embedding_match | 0.6072 | 0.2374 | 0.0441 | 0.6683 |
| gru_sequence | 0.6767 | 0.2225 | 0.0299 | 0.6372 |
