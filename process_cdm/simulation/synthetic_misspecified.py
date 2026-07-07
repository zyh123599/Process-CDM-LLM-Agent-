"""P1-1: misspecified generative worlds — the anti-circularity experiment.

The main synthetic world shares its structural assumptions (cascade,
testlet, hierarchy, embedding-parameterized items) with the diagnosis
model, so Process-CDM winning there partly means "fitting its own data
generating process" (execution doc v2, P1-1 — the reviewer's first
attack). These variants break that circularity from two directions:

- ``NoStructureWorld``: the structure the CDM assumes is ABSENT — no
  cascade, no trajectory random effect, and abilities drawn iid without
  the component hierarchy. Whatever advantage survives here cannot come
  from matching those assumptions.
- ``FlatLogisticWorld``: the data come from a *baseline's own model
  class* — a flat contextual-logistic mechanism over exactly the features
  ContextualLogistic consumes (agent one-hots, q, z, prev_fail,
  agent x skill interactions), with no latent theta, no testlet, and no
  embedding -> outcome link. Here the flat baselines are correctly
  specified and the CDM is the misspecified model; the interesting number
  is how gracefully its advantage degrades / inverts.

Both keep the trajectory machinery (templates, sequences, early stop,
schema) identical so V1-V3 run unchanged.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .synthetic import SyntheticWorld, WorldConfig


class NoStructureWorld(SyntheticWorld):
    """Cascade + testlet off; theta iid across agents (no hierarchy)."""

    name = "no_structure"

    def __init__(self, agents, config: WorldConfig | None = None):
        cfg = replace(config or WorldConfig(),
                      sigma_gamma=0.0, cascade_lambda=0.0)
        super().__init__(agents, cfg)
        # same overall ability spread, but none of it explained by the
        # component covariates: theta ~ iid N(0, sd(theta_orig))
        sd = float(self.theta_true.std())
        self.theta_true = self.rng.normal(0.0, sd, size=self.theta_true.shape)


class FlatLogisticWorld(SyntheticWorld):
    """Outcomes from a flat contextual-logistic mechanism (baseline-native)."""

    name = "flat_logistic"

    def __init__(self, agents, config: WorldConfig | None = None):
        super().__init__(agents, config)
        A, K = len(self.agents), len(self.skill_keys)
        rng = self.rng
        self.intercept_agent = rng.normal(0.6, 0.8, size=A)
        self.w_q = rng.normal(0.0, 0.7, size=K)
        self.W_int = rng.normal(0.0, 0.5, size=(A, K))   # agent x skill
        self.w_z = np.array([-self.cfg.v_context, -self.cfg.v_flaky])
        self.w_prev_fail = -self.cfg.cascade_lambda

    def _step_prob(self, agent_idx, q, qn, emb, z, prev_failed, gamma):
        eta = (self.intercept_agent[agent_idx]
               + float(q @ (self.w_q + self.W_int[agent_idx]))
               + float(self.w_z @ z)
               + self.w_prev_fail * float(prev_failed))
        return 1.0 / (1.0 + np.exp(-eta))

    def ground_truth(self) -> dict:
        gt = super().ground_truth()
        # theta_true is meaningless here; expose the flat parameters instead
        gt["flat_intercepts"] = self.intercept_agent
        gt["flat_W_int"] = self.W_int
        return gt


MISSPECIFIED_WORLDS = {
    "correct": SyntheticWorld,
    "no_structure": NoStructureWorld,
    "flat_logistic": FlatLogisticWorld,
}
