# Synthetic pilot report — preset `full`, ablation `none`

**What this is**: parameter-recovery / pipeline validation on synthetic
trajectories with known ground truth (cascade, testlet, non-static item
difficulty and early termination all ON). It validates the M4 inference
machinery and the V1–V3 experiment pipeline **before** real trajectory
collection. It is *not* evidence about real agents.

- agents: 80 | trajectories: 5120 | steps: 31282
- overall step success rate: 0.467
- model config: `ModelConfig(use_hierarchy=True, use_agent_covariates=True, use_embedding_items=True, use_env_covariates=True, use_testlet=True, use_cascade=True, use_slip_guess=True, svi_steps=5000, learning_rate=0.02, n_posterior_samples=200, seed=4)`
- wall time: 287s

## Headline: CDM vs strongest baseline (AUC)

| experiment | process_cdm | best baseline | gap |
|---|---|---|---|
| V1_heldout_prediction | 0.7119 | gru_sequence 0.6987 | +0.0132 |
| V2_coldstart_n0 | 0.7128 | gru_sequence 0.7057 | +0.0071 |
| V2_coldstart_n5 | 0.7116 | gru_sequence 0.7034 | +0.0082 |
| V2_coldstart_n10 | 0.7119 | gru_sequence 0.7042 | +0.0077 |
| V2_coldstart_n20 | 0.7099 | gru_sequence 0.7022 | +0.0077 |
| V3_compositional_transfer | 0.7085 | gru_sequence 0.7008 | +0.0076 |

Pre-registered criterion: CDM ≥ best baseline on V1 with the gap **widening**
on V2 (cold start) and V3 (unseen task types).

## Ground-truth profile recovery (V1 fit)

- mean per-skill Pearson r(theta_true, theta_est): **0.722**
  (min over skills: 0.597)

Cold-start recovery on new agents (V2 fits):

| trajectories kept per new agent | mean r on new agents |
|---|---|
| 0 | 0.608 |
| 5 | 0.617 |
| 10 | 0.644 |
| 20 | 0.661 |

## Full metric tables

#### V1_heldout_prediction  (n_test = 6328)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | **0.7119** | 0.2159 | 0.0144 | 0.6214 |
| global_sr | 0.5565 | 0.2472 | 0.0118 | 0.6875 |
| tasktype_sr | 0.5597 | 0.2494 | 0.0512 | 0.6927 |
| linucb_ridge | 0.6470 | 0.2352 | 0.0330 | 0.6748 |
| contextual_logistic | 0.6485 | 0.2344 | 0.0322 | 0.6624 |
| embedding_match | 0.6218 | 0.2390 | 0.0265 | 0.6711 |
| gru_sequence | 0.6987 | 0.2200 | 0.0236 | 0.6306 |

#### V2_coldstart_n0  (n_test = 9623)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | **0.7128** | 0.2163 | 0.0217 | 0.6221 |
| global_sr | 0.5000 | 0.2507 | 0.0294 | 0.6946 |
| tasktype_sr | 0.5000 | 0.2507 | 0.0294 | 0.6946 |
| linucb_ridge | 0.6496 | 0.2336 | 0.0323 | 0.6595 |
| contextual_logistic | 0.6495 | 0.2337 | 0.0338 | 0.6595 |
| embedding_match | 0.6412 | 0.2395 | 0.0533 | 0.6718 |
| gru_sequence | 0.7057 | 0.2182 | 0.0166 | 0.6265 |

#### V2_coldstart_n5  (n_test = 8853)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | **0.7116** | 0.2166 | 0.0210 | 0.6227 |
| global_sr | 0.5281 | 0.2534 | 0.0613 | 0.7001 |
| tasktype_sr | 0.5210 | 0.2600 | 0.0822 | 0.7159 |
| linucb_ridge | 0.5897 | 0.2666 | 0.1247 | 0.8867 |
| contextual_logistic | 0.6192 | 0.2439 | 0.0622 | 0.6834 |
| embedding_match | 0.6285 | 0.2385 | 0.0289 | 0.6697 |
| gru_sequence | 0.7034 | 0.2193 | 0.0190 | 0.6294 |

#### V2_coldstart_n10  (n_test = 8096)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | **0.7119** | 0.2163 | 0.0149 | 0.6220 |
| global_sr | 0.5291 | 0.2523 | 0.0408 | 0.6980 |
| tasktype_sr | 0.5280 | 0.2640 | 0.0944 | 0.7272 |
| linucb_ridge | 0.6146 | 0.2511 | 0.0859 | 0.7591 |
| contextual_logistic | 0.6281 | 0.2412 | 0.0541 | 0.6770 |
| embedding_match | 0.6194 | 0.2391 | 0.0156 | 0.6709 |
| gru_sequence | 0.7042 | 0.2185 | 0.0142 | 0.6274 |

#### V2_coldstart_n20  (n_test = 6602)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | **0.7099** | 0.2174 | 0.0234 | 0.6247 |
| global_sr | 0.5429 | 0.2488 | 0.0074 | 0.6908 |
| tasktype_sr | 0.5372 | 0.2582 | 0.0845 | 0.7119 |
| linucb_ridge | 0.6346 | 0.2407 | 0.0524 | 0.7054 |
| contextual_logistic | 0.6416 | 0.2366 | 0.0388 | 0.6669 |
| embedding_match | 0.6207 | 0.2388 | 0.0143 | 0.6704 |
| gru_sequence | 0.7022 | 0.2196 | 0.0233 | 0.6300 |

#### V3_compositional_transfer  (n_test = 7993)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | **0.7085** | 0.2169 | 0.0196 | 0.6233 |
| global_sr | 0.5550 | 0.2477 | 0.0168 | 0.6885 |
| tasktype_sr | 0.5550 | 0.2477 | 0.0168 | 0.6885 |
| linucb_ridge | 0.6459 | 0.2351 | 0.0317 | 0.6693 |
| contextual_logistic | 0.6496 | 0.2338 | 0.0289 | 0.6603 |
| embedding_match | 0.6127 | 0.2419 | 0.0405 | 0.6776 |
| gru_sequence | 0.7008 | 0.2194 | 0.0115 | 0.6293 |
