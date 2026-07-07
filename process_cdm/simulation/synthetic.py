"""Synthetic generative world for parameter-recovery / pipeline validation.

Purpose (pre-registered engineering gate, month-1): before spending budget
on real trajectory collection, verify on data with *known ground truth* that

1. the M4 model recovers agent skill profiles θ (identifiability check),
2. the V1/V2/V3 experiment pipeline shows the expected structural gaps
   (CDM ≳ baselines in-distribution; gap widens on cold-start and unseen
   task types) when the world truly has compositional skill structure.

The world deliberately violates classical CDM assumptions exactly the way
real agent trajectories do (research plan §4): within-trajectory cascade
(prev-step failure penalty + trajectory random effect), non-static item
difficulty (embedding + environment covariates), and early termination
after repeated failures.

This is a validation harness for the *inference machinery*, not evidence
about real agents — the report generated from it says so explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..population.builder import agent_feature_matrix, agent_feature_names
from ..schemas import AgentSpec, Step, Trajectory
from ..skills.qmatrix import QMatrix
from ..skills.taxonomy import SKILL_KEYS

# ---------------------------------------------------------------------------
# Step templates (rows of the ground-truth Q-matrix) and task types
# ---------------------------------------------------------------------------

# template -> (skills, action_type, primary verifiable signal)
STEP_TEMPLATES: dict[str, tuple[list[str], str, str]] = {
    "parse_request":    (["req_understanding"], "plan", "constraint_maintained"),
    "make_plan":        (["planning", "req_understanding"], "plan", "constraint_maintained"),
    "select_tool":      (["tool_selection"], "tool_call", "tool_choice_correct"),
    "construct_args":   (["param_construction"], "tool_call", "args_schema_valid"),
    "read_response":    (["env_observation"], "observe", "response_field_hit"),
    "update_state":     (["state_tracking", "env_observation"], "observe", "constraint_maintained"),
    "locate_file":      (["code_editing", "env_observation"], "file_edit", "file_located_correct"),
    "edit_code":        (["code_editing"], "file_edit", "diff_applies_and_compiles"),
    "run_tests":        (["testing_verification"], "run_tests", "tests_pass"),
    "diagnose_error":   (["error_recovery", "env_observation"], "observe", "error_recovered"),
    "retry_tool_fixed": (["error_recovery", "param_construction"], "tool_call", "error_recovered"),
    "patch_code_fix":   (["error_recovery", "code_editing"], "file_edit", "error_recovered"),
    "recall_context":   (["long_memory"], "observe", "memory_reference_correct"),
    "verify_constraint": (["state_tracking", "testing_verification"], "run_tests", "constraint_maintained"),
    "summarize_progress": (["long_memory", "state_tracking"], "plan", "memory_reference_correct"),
}

# task type -> step-template pool (trajectory ≈ cycles through the pool).
# The two held-out types recombine skills that all appear in training types
# — the V3 compositional-transfer construction.
TASK_TYPES: dict[str, list[str]] = {
    # training types
    "api_orchestration":   ["parse_request", "select_tool", "construct_args",
                            "read_response", "update_state", "recall_context"],
    "retail_workflow":     ["parse_request", "make_plan", "select_tool",
                            "construct_args", "verify_constraint", "update_state"],
    "code_bugfix":         ["parse_request", "locate_file", "edit_code",
                            "run_tests", "diagnose_error", "patch_code_fix"],
    "code_feature":        ["make_plan", "locate_file", "edit_code",
                            "run_tests", "recall_context"],
    "flaky_api_recovery":  ["select_tool", "construct_args", "read_response",
                            "diagnose_error", "retry_tool_fixed"],
    "long_context_qa":     ["parse_request", "recall_context", "read_response",
                            "summarize_progress"],
    # held-out types (unseen combinations of seen skills) — V3
    "code_fix_under_constraints": ["locate_file", "edit_code", "verify_constraint",
                                   "run_tests", "recall_context"],
    "planned_api_migration":      ["make_plan", "select_tool", "construct_args",
                                   "update_state", "run_tests"],
}

HELDOUT_TASK_TYPES: list[str] = ["code_fix_under_constraints", "planned_api_migration"]

ENV_COVARIATES: list[str] = ["context_len_frac", "tool_flaky"]


def build_template_qmatrix() -> QMatrix:
    return QMatrix.from_dict({k: v[0] for k, v in STEP_TEMPLATES.items()})


# ---------------------------------------------------------------------------
# Ground-truth agent abilities from component design (mirrors M1 intent)
# ---------------------------------------------------------------------------

def _true_component_effects(feature_names: list[str],
                            skill_keys: list[str]) -> np.ndarray:
    """B_true (P × K): designed skill-structure differences between variants
    ("strong planner / weak tools" etc., research plan M1)."""
    P, K = len(feature_names), len(skill_keys)
    B = np.zeros((P, K))
    ski = {k: i for i, k in enumerate(skill_keys)}

    backbone_tier = {
        "backbone=qwen2.5-7b": 0.00,
        "backbone=llama-3.1-8b": 0.05,
        "backbone=qwen2.5-14b": 0.35,
        "backbone=gpt-4o-mini": 0.50,
        "backbone=deepseek-v3": 0.60,
    }
    for f, tier in backbone_tier.items():
        if f in feature_names:
            B[feature_names.index(f), :] = tier

    def add(feature: str, skill: str, val: float) -> None:
        if feature in feature_names and skill in ski:
            B[feature_names.index(feature), ski[skill]] += val

    add("planner", "planning", 0.80)
    add("planner", "state_tracking", 0.40)
    add("planner", "req_understanding", 0.20)
    add("reflection", "error_recovery", 0.80)
    add("reflection", "testing_verification", 0.40)
    add("toolset_full", "tool_selection", 0.70)
    add("toolset_full", "param_construction", 0.35)
    add("memory", "long_memory", 0.80)
    add("memory", "state_tracking", 0.30)
    return B


# ---------------------------------------------------------------------------
# World
# ---------------------------------------------------------------------------

@dataclass
class WorldConfig:
    tasks_per_type: int = 8
    min_steps: int = 6
    max_steps: int = 10
    embedding_dim: int = 16
    theta_indiv_sd: float = 0.30      # individual deviation beyond components
    sigma_gamma: float = 0.50         # trajectory (testlet) effect sd
    cascade_lambda: float = 0.90      # previous-failure penalty on eta
    slip: float = 0.06
    guess: float = 0.08
    b0: float = 0.35                  # global difficulty intercept
    w_scale: float = 0.60             # embedding→difficulty weight scale
    v_context: float = 0.90           # long-context difficulty coefficient
    v_flaky: float = 1.40             # flaky-tool difficulty coefficient
    emb_noise: float = 0.30           # instance-level embedding jitter
    p_tool_flaky: float = 0.15        # chance a tool step hits a flaky env
    early_stop_consecutive_failures: int = 3
    seed: int = 0
    skill_keys: list[str] = field(default_factory=lambda: list(SKILL_KEYS))


class SyntheticWorld:
    """Samples schema-identical trajectories from a known generative model."""

    def __init__(self, agents: list[AgentSpec], config: WorldConfig | None = None):
        self.agents = list(agents)
        self.cfg = config or WorldConfig()
        self.rng = np.random.default_rng(self.cfg.seed)
        self.skill_keys = self.cfg.skill_keys
        K = len(self.skill_keys)

        self.qmatrix = build_template_qmatrix()
        self.feature_names = agent_feature_names()
        X = agent_feature_matrix(self.agents)                      # (A, P)
        self.B_true = _true_component_effects(self.feature_names, self.skill_keys)
        mu_true = self.rng.normal(0.0, 0.15, size=K)
        self.theta_true = (mu_true + X @ self.B_true
                           + self.rng.normal(0.0, self.cfg.theta_indiv_sd, size=(len(self.agents), K)))

        E = self.cfg.embedding_dim
        self.template_names = list(STEP_TEMPLATES.keys())
        self.template_emb = {t: self.rng.normal(0.0, 1.0, size=E) / np.sqrt(E)
                             for t in self.template_names}
        self.w_true = self.rng.normal(0.0, self.cfg.w_scale, size=E)
        self.v_true = np.array([self.cfg.v_context, self.cfg.v_flaky])

    # -- ground truth export -------------------------------------------------
    def ground_truth(self) -> dict:
        return {
            "theta_true": self.theta_true,
            "agent_ids": [a.agent_id for a in self.agents],
            "skill_keys": self.skill_keys,
            "b0": self.cfg.b0,
            "w_true": self.w_true,
            "v_true": self.v_true,
            "sigma_gamma": self.cfg.sigma_gamma,
            "cascade_lambda": self.cfg.cascade_lambda,
            "slip": self.cfg.slip,
            "guess": self.cfg.guess,
        }

    # -- outcome model (hook overridden by misspecified variants, P1-1) -------
    def _step_prob(self, agent_idx: int, q: np.ndarray, qn: np.ndarray,
                   emb: np.ndarray, z: np.ndarray, prev_failed: bool,
                   gamma: float) -> float:
        cfg = self.cfg
        theta = self.theta_true[agent_idx]
        b = cfg.b0 + float(self.w_true @ emb) + float(self.v_true @ z)
        eta = float(qn @ theta) - b + gamma - cfg.cascade_lambda * float(prev_failed)
        return cfg.guess + (1.0 - cfg.slip - cfg.guess) / (1.0 + np.exp(-eta))

    # -- sampling -------------------------------------------------------------
    def _sample_task_steps(self, task_type: str) -> list[str]:
        pool = TASK_TYPES[task_type]
        L = int(self.rng.integers(self.cfg.min_steps, self.cfg.max_steps + 1))
        seq = [pool[i % len(pool)] for i in range(L)]
        # jitter: swap a couple of adjacent steps so orderings vary
        for _ in range(2):
            if L > 2:
                i = int(self.rng.integers(0, L - 1))
                seq[i], seq[i + 1] = seq[i + 1], seq[i]
        return seq

    def run_trajectory(self, agent_idx: int, task_id: str, task_type: str,
                       traj_id: str) -> Trajectory:
        cfg = self.cfg
        agent = self.agents[agent_idx]
        gamma = self.rng.normal(0.0, cfg.sigma_gamma)
        seq = self._sample_task_steps(task_type)

        steps: list[Step] = []
        prev_failed = False
        consec_fail = 0
        terminated_early = False
        for j, tname in enumerate(seq):
            skills, action_type, signal_name = STEP_TEMPLATES[tname]
            q = self.qmatrix.q_vector(tname)
            qn = q / np.sqrt(q.sum())
            emb = self.template_emb[tname] + self.rng.normal(0.0, cfg.emb_noise, size=cfg.embedding_dim)
            is_tool = action_type == "tool_call"
            z = np.array([
                min(1.0, j / max(1, len(seq) - 1) + self.rng.normal(0, 0.05)),
                1.0 if (is_tool and self.rng.random() < cfg.p_tool_flaky) else 0.0,
            ])
            z[0] = float(np.clip(z[0], 0.0, 1.0))
            p = self._step_prob(agent_idx, q, qn, emb, z, prev_failed, gamma)
            y = float(self.rng.random() < p)

            steps.append(Step(
                index=j,
                action_type=action_type,
                text=f"[{task_type}] step {j}: {tname}",
                q_skills=list(skills),
                y=y,
                signals={signal_name: bool(y)},
                judge_source="program",
                z={"context_len_frac": float(z[0]), "tool_flaky": float(z[1])},
                prev_failed=bool(prev_failed),
                tool_name=tname if is_tool else None,
                embedding=[float(x) for x in emb],
            ))
            prev_failed = y == 0.0
            consec_fail = consec_fail + 1 if prev_failed else 0
            if consec_fail >= cfg.early_stop_consecutive_failures and j + 1 < len(seq):
                terminated_early = True
                break

        ys = [s.y for s in steps]
        return Trajectory(
            traj_id=traj_id,
            agent_id=agent.agent_id,
            task_id=task_id,
            task_type=task_type,
            steps=steps,
            success=(not terminated_early) and (float(np.mean(ys)) >= 0.7),
            terminated_early=terminated_early,
            tokens_used=int(200 * len(steps) + self.rng.integers(0, 200)),
            tool_calls_used=sum(1 for s in steps if s.action_type == "tool_call"),
        )

    def generate(self, task_types: list[str] | None = None,
                 tasks_per_type: int | None = None) -> list[Trajectory]:
        """Every agent runs every task instance (full design matrix)."""
        task_types = task_types or list(TASK_TYPES.keys())
        n_per = tasks_per_type or self.cfg.tasks_per_type
        trajs: list[Trajectory] = []
        for tt in task_types:
            for k in range(n_per):
                task_id = f"{tt}#{k:03d}"
                for ai in range(len(self.agents)):
                    traj_id = f"{self.agents[ai].agent_id}__{task_id}"
                    trajs.append(self.run_trajectory(ai, task_id, tt, traj_id))
        return trajs
