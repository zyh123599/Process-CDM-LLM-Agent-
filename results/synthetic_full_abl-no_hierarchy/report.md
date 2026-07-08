# Synthetic pilot report — preset `full`, ablation `no_hierarchy`

**What this is**: parameter-recovery / pipeline validation on synthetic
trajectories with known ground truth (cascade, testlet, non-static item
difficulty and early termination all ON). It validates the M4 inference
machinery and the V1–V3 experiment pipeline **before** real trajectory
collection. It is *not* evidence about real agents.

- agents: 80 | trajectories: 5120 | steps: 29050
- overall step success rate: 0.397
- model config: `ModelConfig(use_hierarchy=False, use_agent_covariates=False, use_embedding_items=True, use_env_covariates=True, use_testlet=True, use_cascade=True, use_slip_guess=True, svi_steps=5000, learning_rate=0.02, n_posterior_samples=200, seed=0)`
- wall time: 282s

## Headline: CDM vs strongest baseline (AUC)

| experiment | process_cdm | best baseline | gap |
|---|---|---|---|
| V1_heldout_prediction | 0.7534 | gru_sequence 0.7552 | -0.0018 |
| V2_coldstart_n0 | 0.7466 | gru_sequence 0.7492 | -0.0026 |
| V2_coldstart_n5 | 0.7299 | gru_sequence 0.7473 | -0.0174 |
| V2_coldstart_n10 | 0.7284 | gru_sequence 0.7473 | -0.0189 |
| V2_coldstart_n20 | 0.7327 | gru_sequence 0.7502 | -0.0174 |
| V3_compositional_transfer | 0.7456 | gru_sequence 0.7546 | -0.0090 |

Pre-registered criterion: CDM ≥ best baseline on V1 with the gap **widening**
on V2 (cold start) and V3 (unseen task types).

## Ground-truth profile recovery (V1 fit)

- mean per-skill Pearson r(theta_true, theta_est): **0.533**
  (min over skills: 0.401)

Cold-start recovery on new agents (V2 fits):

| trajectories kept per new agent | mean r on new agents |
|---|---|
| 0 | -0.092 |
| 5 | 0.238 |
| 10 | 0.298 |
| 20 | 0.515 |

## Full metric tables

#### V1_heldout_prediction  (n_test = 5780)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | 0.7534 | 0.1945 | 0.0226 | 0.5740 |
| global_sr | 0.5511 | 0.2370 | 0.0097 | 0.6668 |
| tasktype_sr | 0.5296 | 0.2422 | 0.0551 | 0.6781 |
| linucb_ridge | 0.6463 | 0.2254 | 0.0312 | 0.6470 |
| contextual_logistic | 0.6513 | 0.2236 | 0.0268 | 0.6387 |
| embedding_match | 0.6711 | 0.2196 | 0.0280 | 0.6295 |
| gru_sequence | **0.7552** | 0.1934 | 0.0142 | 0.5710 |

#### V2_coldstart_n0  (n_test = 8577)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | 0.7466 | 0.1974 | 0.0483 | 0.5810 |
| global_sr | 0.5000 | 0.2364 | 0.0232 | 0.6657 |
| tasktype_sr | 0.5000 | 0.2364 | 0.0232 | 0.6657 |
| linucb_ridge | 0.6476 | 0.2215 | 0.0155 | 0.6350 |
| contextual_logistic | 0.6478 | 0.2213 | 0.0128 | 0.6331 |
| embedding_match | 0.7114 | 0.2099 | 0.0526 | 0.6085 |
| gru_sequence | **0.7492** | 0.1936 | 0.0126 | 0.5709 |

#### V2_coldstart_n5  (n_test = 7925)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | 0.7299 | 0.2013 | 0.0209 | 0.5885 |
| global_sr | 0.4936 | 0.2485 | 0.0811 | 0.6949 |
| tasktype_sr | 0.4943 | 0.2520 | 0.1043 | 0.7031 |
| linucb_ridge | 0.5749 | 0.2670 | 0.1632 | 0.9651 |
| contextual_logistic | 0.5972 | 0.2407 | 0.0867 | 0.6816 |
| embedding_match | 0.6846 | 0.2146 | 0.0329 | 0.6175 |
| gru_sequence | **0.7473** | 0.1946 | 0.0107 | 0.5731 |

#### V2_coldstart_n10  (n_test = 7242)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | 0.7284 | 0.2012 | 0.0223 | 0.5882 |
| global_sr | 0.5315 | 0.2393 | 0.0396 | 0.6736 |
| tasktype_sr | 0.5166 | 0.2497 | 0.0907 | 0.6981 |
| linucb_ridge | 0.5902 | 0.2533 | 0.1266 | 0.8918 |
| contextual_logistic | 0.6087 | 0.2369 | 0.0819 | 0.6734 |
| embedding_match | 0.6859 | 0.2127 | 0.0160 | 0.6139 |
| gru_sequence | **0.7473** | 0.1941 | 0.0136 | 0.5715 |

#### V2_coldstart_n20  (n_test = 5838)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | 0.7327 | 0.1993 | 0.0320 | 0.5839 |
| global_sr | 0.5212 | 0.2377 | 0.0549 | 0.6693 |
| tasktype_sr | 0.5191 | 0.2472 | 0.0939 | 0.6923 |
| linucb_ridge | 0.6131 | 0.2370 | 0.0761 | 0.7570 |
| contextual_logistic | 0.6244 | 0.2296 | 0.0563 | 0.6548 |
| embedding_match | 0.6679 | 0.2157 | 0.0232 | 0.6225 |
| gru_sequence | **0.7502** | 0.1923 | 0.0173 | 0.5677 |

#### V3_compositional_transfer  (n_test = 7316)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | 0.7456 | 0.1977 | 0.0335 | 0.5808 |
| global_sr | 0.5388 | 0.2380 | 0.0184 | 0.6690 |
| tasktype_sr | 0.5388 | 0.2380 | 0.0184 | 0.6690 |
| linucb_ridge | 0.6504 | 0.2251 | 0.0352 | 0.6565 |
| contextual_logistic | 0.6553 | 0.2229 | 0.0283 | 0.6374 |
| embedding_match | 0.6747 | 0.2185 | 0.0243 | 0.6277 |
| gru_sequence | **0.7546** | 0.1930 | 0.0157 | 0.5697 |
