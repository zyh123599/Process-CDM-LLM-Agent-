# Synthetic pilot report — preset `pilot`, ablation `no_hierarchy`

**What this is**: parameter-recovery / pipeline validation on synthetic
trajectories with known ground truth (cascade, testlet, non-static item
difficulty and early termination all ON). It validates the M4 inference
machinery and the V1–V3 experiment pipeline **before** real trajectory
collection. It is *not* evidence about real agents.

- agents: 10 | trajectories: 640 | steps: 4023
- overall step success rate: 0.463
- model config: `ModelConfig(use_hierarchy=False, use_agent_covariates=False, use_embedding_items=True, use_env_covariates=True, use_testlet=True, use_cascade=True, use_slip_guess=True, svi_steps=3000, learning_rate=0.02, n_posterior_samples=200, seed=0)`
- wall time: 118s

## Headline: CDM vs strongest baseline (AUC)

| experiment | process_cdm | best baseline | gap |
|---|---|---|---|
| V1_heldout_prediction | 0.6994 | gru_sequence 0.6965 | +0.0028 |
| V2_coldstart_n0 | 0.6889 | gru_sequence 0.6820 | +0.0069 |
| V2_coldstart_n5 | 0.6457 | gru_sequence 0.6815 | -0.0357 |
| V2_coldstart_n10 | 0.6306 | gru_sequence 0.6725 | -0.0419 |
| V2_coldstart_n20 | 0.6593 | gru_sequence 0.6648 | -0.0056 |
| V3_compositional_transfer | 0.7141 | gru_sequence 0.6746 | +0.0395 |

Pre-registered criterion: CDM ≥ best baseline on V1 with the gap **widening**
on V2 (cold start) and V3 (unseen task types).

## Ground-truth profile recovery (V1 fit)

- mean per-skill Pearson r(theta_true, theta_est): **0.610**
  (min over skills: 0.146)

Cold-start recovery on new agents (V2 fits):

| trajectories kept per new agent | mean r on new agents |
|---|---|
| 0 | -0.152 |
| 5 | 0.461 |
| 10 | 0.469 |
| 20 | 0.190 |

## Full metric tables

#### V1_heldout_prediction  (n_test = 837)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | **0.6994** | 0.2197 | 0.0519 | 0.6308 |
| global_sr | 0.5563 | 0.2469 | 0.0067 | 0.6868 |
| tasktype_sr | 0.5348 | 0.2506 | 0.0622 | 0.6950 |
| linucb_ridge | 0.6605 | 0.2305 | 0.0294 | 0.6539 |
| contextual_logistic | 0.6665 | 0.2282 | 0.0255 | 0.6485 |
| embedding_match | 0.6669 | 0.2274 | 0.0430 | 0.6454 |
| gru_sequence | 0.6965 | 0.2200 | 0.0198 | 0.6303 |

#### V2_coldstart_n0  (n_test = 1220)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | **0.6889** | 0.2248 | 0.0437 | 0.6410 |
| global_sr | 0.5000 | 0.2496 | 0.0165 | 0.6924 |
| tasktype_sr | 0.5000 | 0.2496 | 0.0165 | 0.6924 |
| linucb_ridge | 0.6450 | 0.2362 | 0.0397 | 0.6671 |
| contextual_logistic | 0.6436 | 0.2357 | 0.0358 | 0.6652 |
| embedding_match | 0.6367 | 0.2359 | 0.0277 | 0.6641 |
| gru_sequence | 0.6820 | 0.2315 | 0.0780 | 0.6649 |

#### V2_coldstart_n5  (n_test = 1117)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | 0.6457 | 0.2363 | 0.0507 | 0.6663 |
| global_sr | 0.5031 | 0.2518 | 0.0444 | 0.6970 |
| tasktype_sr | 0.4974 | 0.2737 | 0.1107 | 0.7522 |
| linucb_ridge | 0.5757 | 0.2857 | 0.1719 | 0.9991 |
| contextual_logistic | 0.6185 | 0.2464 | 0.0755 | 0.6912 |
| embedding_match | 0.6472 | 0.2333 | 0.0253 | 0.6589 |
| gru_sequence | **0.6815** | 0.2293 | 0.0600 | 0.6569 |

#### V2_coldstart_n10  (n_test = 1021)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | 0.6306 | 0.2417 | 0.0730 | 0.6785 |
| global_sr | 0.5050 | 0.2508 | 0.0186 | 0.6948 |
| tasktype_sr | 0.4751 | 0.2634 | 0.1067 | 0.7214 |
| linucb_ridge | 0.5678 | 0.2753 | 0.1300 | 0.9400 |
| contextual_logistic | 0.6058 | 0.2485 | 0.0895 | 0.6955 |
| embedding_match | 0.6372 | 0.2360 | 0.0239 | 0.6648 |
| gru_sequence | **0.6725** | 0.2277 | 0.0416 | 0.6470 |

#### V2_coldstart_n20  (n_test = 837)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | 0.6593 | 0.2331 | 0.0555 | 0.6598 |
| global_sr | 0.5636 | 0.2512 | 0.0537 | 0.6956 |
| tasktype_sr | 0.4639 | 0.2744 | 0.1342 | 0.7487 |
| linucb_ridge | 0.6180 | 0.2481 | 0.0631 | 0.7002 |
| contextual_logistic | 0.6350 | 0.2403 | 0.0745 | 0.6765 |
| embedding_match | 0.6316 | 0.2405 | 0.0615 | 0.6739 |
| gru_sequence | **0.6648** | 0.2353 | 0.0608 | 0.6681 |

#### V3_compositional_transfer  (n_test = 1010)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | **0.7141** | 0.2156 | 0.0299 | 0.6209 |
| global_sr | 0.5454 | 0.2489 | 0.0265 | 0.6910 |
| tasktype_sr | 0.5454 | 0.2489 | 0.0265 | 0.6910 |
| linucb_ridge | 0.6514 | 0.2330 | 0.0449 | 0.6593 |
| contextual_logistic | 0.6585 | 0.2311 | 0.0258 | 0.6546 |
| embedding_match | 0.6516 | 0.2343 | 0.0399 | 0.6619 |
| gru_sequence | 0.6746 | 0.2275 | 0.0427 | 0.6468 |
