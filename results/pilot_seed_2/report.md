# Synthetic pilot report — preset `pilot`, ablation `none`

**What this is**: parameter-recovery / pipeline validation on synthetic
trajectories with known ground truth (cascade, testlet, non-static item
difficulty and early termination all ON). It validates the M4 inference
machinery and the V1–V3 experiment pipeline **before** real trajectory
collection. It is *not* evidence about real agents.

- agents: 10 | trajectories: 640 | steps: 3982
- overall step success rate: 0.467
- model config: `ModelConfig(use_hierarchy=True, use_agent_covariates=True, use_embedding_items=True, use_env_covariates=True, use_testlet=True, use_cascade=True, use_slip_guess=True, svi_steps=3000, learning_rate=0.02, n_posterior_samples=200, seed=2)`
- wall time: 131s

## Headline: CDM vs strongest baseline (AUC)

| experiment | process_cdm | best baseline | gap |
|---|---|---|---|
| V1_heldout_prediction | 0.6722 | linucb_ridge 0.6426 | +0.0296 |
| V2_coldstart_n0 | 0.6777 | gru_sequence 0.6504 | +0.0273 |
| V2_coldstart_n5 | 0.6702 | gru_sequence 0.6430 | +0.0273 |
| V2_coldstart_n10 | 0.6814 | gru_sequence 0.6534 | +0.0279 |
| V2_coldstart_n20 | 0.6798 | gru_sequence 0.6490 | +0.0308 |
| V3_compositional_transfer | 0.6866 | gru_sequence 0.6641 | +0.0226 |

Pre-registered criterion: CDM ≥ best baseline on V1 with the gap **widening**
on V2 (cold start) and V3 (unseen task types).

## Ground-truth profile recovery (V1 fit)

- mean per-skill Pearson r(theta_true, theta_est): **0.658**
  (min over skills: 0.435)

Cold-start recovery on new agents (V2 fits):

| trajectories kept per new agent | mean r on new agents |
|---|---|
| 0 | 0.143 |
| 5 | 0.280 |
| 10 | 0.284 |
| 20 | 0.134 |

## Full metric tables

#### V1_heldout_prediction  (n_test = 812)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | **0.6722** | 0.2247 | 0.0436 | 0.6402 |
| global_sr | 0.5433 | 0.2462 | 0.0434 | 0.6855 |
| tasktype_sr | 0.5345 | 0.2518 | 0.0668 | 0.6975 |
| linucb_ridge | 0.6426 | 0.2330 | 0.0497 | 0.6583 |
| contextual_logistic | 0.6425 | 0.2327 | 0.0525 | 0.6567 |
| embedding_match | 0.5837 | 0.2432 | 0.0513 | 0.6793 |
| gru_sequence | 0.6262 | 0.2373 | 0.0515 | 0.6678 |

#### V2_coldstart_n0  (n_test = 1146)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | **0.6777** | 0.2248 | 0.0260 | 0.6406 |
| global_sr | 0.5000 | 0.2479 | 0.0310 | 0.6890 |
| tasktype_sr | 0.5000 | 0.2479 | 0.0310 | 0.6890 |
| linucb_ridge | 0.6323 | 0.2366 | 0.0519 | 0.6659 |
| contextual_logistic | 0.6312 | 0.2347 | 0.0313 | 0.6618 |
| embedding_match | 0.6242 | 0.2406 | 0.0615 | 0.6743 |
| gru_sequence | 0.6504 | 0.2328 | 0.0474 | 0.6585 |

#### V2_coldstart_n5  (n_test = 1058)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | **0.6702** | 0.2261 | 0.0249 | 0.6431 |
| global_sr | 0.5236 | 0.2518 | 0.0647 | 0.6970 |
| tasktype_sr | 0.4806 | 0.2794 | 0.1397 | 0.7642 |
| linucb_ridge | 0.5369 | 0.3062 | 0.2116 | 1.1995 |
| contextual_logistic | 0.5629 | 0.2650 | 0.1169 | 0.7351 |
| embedding_match | 0.6035 | 0.2401 | 0.0429 | 0.6730 |
| gru_sequence | 0.6430 | 0.2395 | 0.0793 | 0.6733 |

#### V2_coldstart_n10  (n_test = 952)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | **0.6814** | 0.2232 | 0.0289 | 0.6371 |
| global_sr | 0.5154 | 0.2476 | 0.0430 | 0.6883 |
| tasktype_sr | 0.4929 | 0.2667 | 0.1191 | 0.7318 |
| linucb_ridge | 0.5899 | 0.2499 | 0.0883 | 0.7078 |
| contextual_logistic | 0.6096 | 0.2413 | 0.0580 | 0.6762 |
| embedding_match | 0.6196 | 0.2392 | 0.0393 | 0.6713 |
| gru_sequence | 0.6534 | 0.2319 | 0.0527 | 0.6560 |

#### V2_coldstart_n20  (n_test = 760)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | **0.6798** | 0.2230 | 0.0366 | 0.6366 |
| global_sr | 0.5413 | 0.2467 | 0.0487 | 0.6866 |
| tasktype_sr | 0.4830 | 0.2685 | 0.1111 | 0.7348 |
| linucb_ridge | 0.5966 | 0.2465 | 0.0900 | 0.6882 |
| contextual_logistic | 0.6076 | 0.2414 | 0.0647 | 0.6762 |
| embedding_match | 0.6199 | 0.2378 | 0.0453 | 0.6683 |
| gru_sequence | 0.6490 | 0.2311 | 0.0487 | 0.6537 |

#### V3_compositional_transfer  (n_test = 1004)

| method | auc | brier | ece | logloss |
|---|---|---|---|---|
| process_cdm | **0.6866** | 0.2248 | 0.0495 | 0.6406 |
| global_sr | 0.5404 | 0.2494 | 0.0159 | 0.6920 |
| tasktype_sr | 0.5404 | 0.2494 | 0.0159 | 0.6920 |
| linucb_ridge | 0.6207 | 0.2411 | 0.0498 | 0.6768 |
| contextual_logistic | 0.6190 | 0.2407 | 0.0507 | 0.6749 |
| embedding_match | 0.5982 | 0.2432 | 0.0362 | 0.6792 |
| gru_sequence | 0.6641 | 0.2295 | 0.0257 | 0.6505 |
