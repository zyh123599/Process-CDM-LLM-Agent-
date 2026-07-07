# Synthetic pilot report — preset `full`, ablation `none`

**What this is**: parameter-recovery / pipeline validation on synthetic
trajectories with known ground truth (cascade, testlet, non-static item
difficulty and early termination all ON). It validates the M4 inference
machinery and the V1–V3 experiment pipeline **before** real trajectory
collection. It is *not* evidence about real agents.

- agents: 80 | trajectories: 5120 | steps: 29844
- overall step success rate: 0.414
- model config: `ModelConfig(use_hierarchy=True, use_agent_covariates=True, use_embedding_items=True, use_env_covariates=True, use_testlet=True, use_cascade=True, use_slip_guess=True, svi_steps=5000, learning_rate=0.02, n_posterior_samples=200, seed=2)`
- wall time: 284s

## Headline: CDM vs strongest baseline (AUC)

| experiment | process_cdm | best baseline | gap |
|---|---|---|---|
| V1_heldout_prediction | 0.7175 | gru_sequence 0.7079 | +0.0096 |
| V2_coldstart_n0 | 0.7107 | gru_sequence 0.7094 | +0.0013 |
| V2_coldstart_n5 | 0.7072 | gru_sequence 0.7031 | +0.0041 |
| V2_coldstart_n10 | 0.7120 | gru_sequence 0.7035 | +0.0085 |
| V2_coldstart_n20 | 0.7074 | gru_sequence 0.7028 | +0.0046 |
| V3_compositional_transfer | 0.7144 | gru_sequence 0.7112 | +0.0033 |

Pre-registered criterion: CDM ≥ best baseline on V1 with the gap **widening**
on V2 (cold start) and V3 (unseen task types).

## Ground-truth profile recovery (V1 fit)

- mean per-skill Pearson r(theta_true, theta_est): **0.692**
  (min over skills: 0.530)

Cold-start recovery on new agents (V2 fits):

| trajectories kept per new agent | mean r on new agents |
|---|---|
| 0 | 0.564 |
| 5 | 0.588 |
| 10 | 0.594 |
| 20 | 0.633 |

## Full metric tables

#### V1_heldout_prediction  (n_test = 6020)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | **0.7175** | 0.2098 | 0.0127 | 0.6073 |
| global_sr | 0.5698 | 0.2402 | 0.0097 | 0.6733 |
| tasktype_sr | 0.5688 | 0.2418 | 0.0349 | 0.6771 |
| linucb_ridge | 0.6508 | 0.2288 | 0.0244 | 0.6666 |
| contextual_logistic | 0.6537 | 0.2276 | 0.0240 | 0.6470 |
| embedding_match | 0.6401 | 0.2293 | 0.0187 | 0.6498 |
| gru_sequence | 0.7079 | 0.2126 | 0.0067 | 0.6136 |

#### V2_coldstart_n0  (n_test = 8922)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | **0.7107** | 0.2093 | 0.0070 | 0.6059 |
| global_sr | 0.5000 | 0.2409 | 0.0146 | 0.6749 |
| tasktype_sr | 0.5000 | 0.2409 | 0.0146 | 0.6749 |
| linucb_ridge | 0.6483 | 0.2253 | 0.0156 | 0.6415 |
| contextual_logistic | 0.6482 | 0.2251 | 0.0060 | 0.6411 |
| embedding_match | 0.6444 | 0.2277 | 0.0342 | 0.6471 |
| gru_sequence | 0.7094 | 0.2096 | 0.0148 | 0.6067 |

#### V2_coldstart_n5  (n_test = 8231)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | **0.7072** | 0.2100 | 0.0089 | 0.6077 |
| global_sr | 0.5153 | 0.2551 | 0.1122 | 0.7122 |
| tasktype_sr | 0.5171 | 0.2604 | 0.1226 | 0.7235 |
| linucb_ridge | 0.5808 | 0.2718 | 0.1662 | 1.0336 |
| contextual_logistic | 0.6019 | 0.2464 | 0.1055 | 0.6963 |
| embedding_match | 0.6232 | 0.2295 | 0.0039 | 0.6507 |
| gru_sequence | 0.7031 | 0.2111 | 0.0110 | 0.6100 |

#### V2_coldstart_n10  (n_test = 7547)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | **0.7120** | 0.2088 | 0.0074 | 0.6050 |
| global_sr | 0.5316 | 0.2438 | 0.0413 | 0.6832 |
| tasktype_sr | 0.5278 | 0.2548 | 0.1003 | 0.7097 |
| linucb_ridge | 0.6055 | 0.2506 | 0.1057 | 0.8322 |
| contextual_logistic | 0.6212 | 0.2368 | 0.0659 | 0.6707 |
| embedding_match | 0.6348 | 0.2277 | 0.0097 | 0.6469 |
| gru_sequence | 0.7035 | 0.2112 | 0.0095 | 0.6102 |

#### V2_coldstart_n20  (n_test = 6142)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | **0.7074** | 0.2104 | 0.0081 | 0.6085 |
| global_sr | 0.5492 | 0.2411 | 0.0297 | 0.6757 |
| tasktype_sr | 0.5229 | 0.2552 | 0.0919 | 0.7110 |
| linucb_ridge | 0.6212 | 0.2391 | 0.0752 | 0.7225 |
| contextual_logistic | 0.6304 | 0.2332 | 0.0590 | 0.6621 |
| embedding_match | 0.6332 | 0.2280 | 0.0136 | 0.6474 |
| gru_sequence | 0.7028 | 0.2118 | 0.0201 | 0.6119 |

#### V3_compositional_transfer  (n_test = 7494)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | **0.7144** | 0.2113 | 0.0182 | 0.6104 |
| global_sr | 0.5647 | 0.2416 | 0.0144 | 0.6761 |
| tasktype_sr | 0.5647 | 0.2416 | 0.0144 | 0.6761 |
| linucb_ridge | 0.6465 | 0.2330 | 0.0397 | 0.6759 |
| contextual_logistic | 0.6510 | 0.2308 | 0.0382 | 0.6548 |
| embedding_match | 0.6406 | 0.2307 | 0.0237 | 0.6538 |
| gru_sequence | 0.7112 | 0.2122 | 0.0189 | 0.6128 |
