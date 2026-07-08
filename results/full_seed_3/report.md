# Synthetic pilot report — preset `full`, ablation `none`

**What this is**: parameter-recovery / pipeline validation on synthetic
trajectories with known ground truth (cascade, testlet, non-static item
difficulty and early termination all ON). It validates the M4 inference
machinery and the V1–V3 experiment pipeline **before** real trajectory
collection. It is *not* evidence about real agents.

- agents: 80 | trajectories: 5120 | steps: 30567
- overall step success rate: 0.440
- model config: `ModelConfig(use_hierarchy=True, use_agent_covariates=True, use_embedding_items=True, use_env_covariates=True, use_testlet=True, use_cascade=True, use_slip_guess=True, svi_steps=5000, learning_rate=0.02, n_posterior_samples=200, seed=3)`
- wall time: 279s

## Headline: CDM vs strongest baseline (AUC)

| experiment | process_cdm | best baseline | gap |
|---|---|---|---|
| V1_heldout_prediction | 0.7208 | gru_sequence 0.7153 | +0.0055 |
| V2_coldstart_n0 | 0.7086 | gru_sequence 0.7020 | +0.0066 |
| V2_coldstart_n5 | 0.7073 | gru_sequence 0.7007 | +0.0066 |
| V2_coldstart_n10 | 0.7056 | gru_sequence 0.7017 | +0.0040 |
| V2_coldstart_n20 | 0.7086 | gru_sequence 0.7034 | +0.0052 |
| V3_compositional_transfer | 0.7093 | gru_sequence 0.7037 | +0.0056 |

Pre-registered criterion: CDM ≥ best baseline on V1 with the gap **widening**
on V2 (cold start) and V3 (unseen task types).

## Ground-truth profile recovery (V1 fit)

- mean per-skill Pearson r(theta_true, theta_est): **0.729**
  (min over skills: 0.555)

Cold-start recovery on new agents (V2 fits):

| trajectories kept per new agent | mean r on new agents |
|---|---|
| 0 | 0.620 |
| 5 | 0.627 |
| 10 | 0.619 |
| 20 | 0.633 |

## Full metric tables

#### V1_heldout_prediction  (n_test = 6103)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | **0.7208** | 0.2099 | 0.0110 | 0.6078 |
| global_sr | 0.5550 | 0.2438 | 0.0194 | 0.6807 |
| tasktype_sr | 0.5624 | 0.2453 | 0.0481 | 0.6840 |
| linucb_ridge | 0.6606 | 0.2283 | 0.0302 | 0.6579 |
| contextual_logistic | 0.6647 | 0.2265 | 0.0241 | 0.6448 |
| embedding_match | 0.6257 | 0.2347 | 0.0310 | 0.6618 |
| gru_sequence | 0.7153 | 0.2117 | 0.0134 | 0.6119 |

#### V2_coldstart_n0  (n_test = 8851)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | **0.7086** | 0.2110 | 0.0129 | 0.6101 |
| global_sr | 0.5000 | 0.2439 | 0.0399 | 0.6808 |
| tasktype_sr | 0.5000 | 0.2439 | 0.0399 | 0.6808 |
| linucb_ridge | 0.6569 | 0.2260 | 0.0356 | 0.6432 |
| contextual_logistic | 0.6570 | 0.2256 | 0.0310 | 0.6423 |
| embedding_match | 0.6378 | 0.2315 | 0.0467 | 0.6553 |
| gru_sequence | 0.7020 | 0.2133 | 0.0159 | 0.6158 |

#### V2_coldstart_n5  (n_test = 8150)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | **0.7073** | 0.2111 | 0.0138 | 0.6102 |
| global_sr | 0.5280 | 0.2474 | 0.0578 | 0.6885 |
| tasktype_sr | 0.5178 | 0.2565 | 0.0946 | 0.7110 |
| linucb_ridge | 0.6006 | 0.2618 | 0.1373 | 0.8818 |
| contextual_logistic | 0.6259 | 0.2379 | 0.0727 | 0.6718 |
| embedding_match | 0.6310 | 0.2310 | 0.0340 | 0.6541 |
| gru_sequence | 0.7007 | 0.2133 | 0.0193 | 0.6155 |

#### V2_coldstart_n10  (n_test = 7415)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | **0.7056** | 0.2113 | 0.0138 | 0.6108 |
| global_sr | 0.5333 | 0.2433 | 0.0498 | 0.6797 |
| tasktype_sr | 0.5190 | 0.2554 | 0.0998 | 0.7081 |
| linucb_ridge | 0.6156 | 0.2452 | 0.0919 | 0.7588 |
| contextual_logistic | 0.6350 | 0.2328 | 0.0540 | 0.6603 |
| embedding_match | 0.6272 | 0.2305 | 0.0265 | 0.6529 |
| gru_sequence | 0.7017 | 0.2129 | 0.0232 | 0.6147 |

#### V2_coldstart_n20  (n_test = 5997)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | **0.7086** | 0.2103 | 0.0114 | 0.6086 |
| global_sr | 0.5408 | 0.2407 | 0.0216 | 0.6745 |
| tasktype_sr | 0.5193 | 0.2534 | 0.0936 | 0.7041 |
| linucb_ridge | 0.6292 | 0.2346 | 0.0589 | 0.6796 |
| contextual_logistic | 0.6402 | 0.2296 | 0.0415 | 0.6523 |
| embedding_match | 0.6284 | 0.2295 | 0.0081 | 0.6507 |
| gru_sequence | 0.7034 | 0.2122 | 0.0209 | 0.6131 |

#### V3_compositional_transfer  (n_test = 7838)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | **0.7093** | 0.2158 | 0.0106 | 0.6210 |
| global_sr | 0.5621 | 0.2464 | 0.0275 | 0.6859 |
| tasktype_sr | 0.5621 | 0.2464 | 0.0275 | 0.6859 |
| linucb_ridge | 0.6493 | 0.2344 | 0.0327 | 0.6677 |
| contextual_logistic | 0.6546 | 0.2323 | 0.0287 | 0.6582 |
| embedding_match | 0.6253 | 0.2376 | 0.0340 | 0.6682 |
| gru_sequence | 0.7037 | 0.2176 | 0.0117 | 0.6250 |
