"""M5: profile-driven routing (phase-2 skeleton, functional core only).

Implemented now because phase-1 artifacts already determine its interface:

- routing rule  argmax_a E[P(success | theta_a, q_hat, z)] - mu * cost_a,
  with expectation over the theta posterior (so uncertainty is available
  for optimistic/robust variants);
- counterfactual explanation ("had we routed to agent B, estimated success
  p'") straight from the same table — experiment R4 material;
- Fisher-information probe selection for the new-agent onboarding pack
  (20–30 probe steps, CAT idea).

Online posterior recursion after each new trajectory is phase-2 work and
shares math with direction 1 (SkillTrack-RL); see research plan §10.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..diagnosis.model import DiagnosisModel
from ..schemas import AgentSpec


@dataclass
class RouteDecision:
    agent_id: str
    p_success: float
    p_success_sd: float
    cost: float
    utility: float
    ranking: list[dict]          # full per-agent table (counterfactuals)


class ProfileRouter:
    def __init__(self, model: DiagnosisModel, agents: list[AgentSpec],
                 mu_cost: float = 0.0, risk_bonus: float = 0.0):
        """``risk_bonus`` > 0 gives UCB-style exploration on uncertain
        profiles; < 0 gives a conservative lower-confidence route."""
        self.model = model
        self.agents = list(agents)
        self.mu_cost = mu_cost
        self.risk_bonus = risk_bonus

    def route(self, q_hat: np.ndarray, emb: np.ndarray | None = None,
              z: np.ndarray | None = None,
              exclude: set[str] | None = None) -> RouteDecision:
        emb = np.zeros(0) if emb is None else np.asarray(emb)
        z = np.zeros(0) if z is None else np.asarray(z)
        qn = np.asarray(q_hat, dtype=float)
        if qn.sum() <= 0:
            raise ValueError("q_hat must require at least one skill")
        qn = qn / np.sqrt(qn.sum())

        mean, sd = self.model.predict_step_proba_for_agents(qn, emb, z)
        table = []
        for i, a in enumerate(self.agents):
            score = mean[i] + self.risk_bonus * sd[i]
            utility = score - self.mu_cost * a.cost_per_1k_tokens
            table.append({
                "agent_id": a.agent_id, "p_success": float(mean[i]),
                "p_success_sd": float(sd[i]),
                "cost_per_1k_tokens": a.cost_per_1k_tokens,
                "utility": float(utility),
            })
        table.sort(key=lambda r: r["utility"], reverse=True)
        pick = next(r for r in table
                    if not exclude or r["agent_id"] not in exclude)
        return RouteDecision(
            agent_id=pick["agent_id"], p_success=pick["p_success"],
            p_success_sd=pick["p_success_sd"],
            cost=pick["cost_per_1k_tokens"], utility=pick["utility"],
            ranking=table,
        )


def select_probe_steps(candidate_q: np.ndarray, candidate_b: np.ndarray,
                       prior_mean: np.ndarray, prior_sd: np.ndarray,
                       n_probes: int = 25) -> list[int]:
    """Greedy D-optimal-style probe selection for onboarding diagnosis.

    For a logistic item with normalized skill loading qn and difficulty b,
    the Fisher information about theta is I = p(1-p) * qn qn^T. We greedily
    pick items maximizing the uncertainty-weighted information gain
    sum_k qn_k^2 * p(1-p) * sigma_k^2, then shrink sigma_k accordingly —
    a diagonal approximation of the posterior covariance update.
    """
    q = np.asarray(candidate_q, dtype=float)
    b = np.asarray(candidate_b, dtype=float)
    qn = q / np.sqrt(np.clip(q.sum(axis=1, keepdims=True), 1.0, None))
    var = np.asarray(prior_sd, dtype=float) ** 2
    theta = np.asarray(prior_mean, dtype=float)

    chosen: list[int] = []
    avail = set(range(len(q)))
    for _ in range(min(n_probes, len(q))):
        eta = qn @ theta - b
        p = 1.0 / (1.0 + np.exp(-eta))
        info = p * (1 - p)
        gain = (qn ** 2 * var.reshape(1, -1)).sum(axis=1) * info
        gain[[i for i in range(len(q)) if i not in avail]] = -np.inf
        best = int(np.argmax(gain))
        chosen.append(best)
        avail.discard(best)
        # posterior variance shrink: 1/var_k += qn_k^2 * info
        var = 1.0 / (1.0 / np.clip(var, 1e-8, None) + qn[best] ** 2 * info[best])
    return chosen
