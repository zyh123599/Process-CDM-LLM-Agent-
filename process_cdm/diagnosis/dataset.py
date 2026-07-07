"""Flatten trajectory corpora into dense arrays for the M4 model & baselines."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..population.builder import agent_feature_matrix
from ..schemas import AgentSpec, Trajectory
from ..skills.qmatrix import QMatrix
from ..skills.taxonomy import SKILL_KEYS


@dataclass
class ModelArrays:
    """Step-level observation arrays (N steps total) plus index maps."""

    y: np.ndarray               # (N,) float in {0,1}
    agent_idx: np.ndarray       # (N,) int
    traj_idx: np.ndarray        # (N,) int
    task_type_idx: np.ndarray   # (N,) int
    q: np.ndarray               # (N, K) binary skill requirements
    qn: np.ndarray              # (N, K) row-normalized q (q / sqrt(|q|))
    emb: np.ndarray             # (N, E) step text embeddings
    z: np.ndarray               # (N, D) environment covariates
    prev_fail: np.ndarray       # (N,) float in {0,1}
    step_index: np.ndarray      # (N,) int position within trajectory

    agent_ids: list[str]
    task_types: list[str]
    traj_ids: list[str]
    traj_agent_idx: np.ndarray  # (T,) agent of each trajectory
    traj_type_idx: np.ndarray   # (T,) task type of each trajectory
    agent_features: np.ndarray  # (A, P) component covariates
    skill_keys: list[str]
    z_keys: list[str]
    step_text: list[str] | None = None  # raw step text (LLM-direct baseline)
    meta: dict = field(default_factory=dict)

    @property
    def n_obs(self) -> int:
        return int(self.y.shape[0])

    @property
    def n_agents(self) -> int:
        return len(self.agent_ids)

    @property
    def n_trajs(self) -> int:
        return len(self.traj_ids)

    @property
    def n_skills(self) -> int:
        return len(self.skill_keys)


def build_arrays(trajs: list[Trajectory], agents: list[AgentSpec],
                 skill_keys: list[str] | None = None,
                 z_keys: list[str] | None = None) -> ModelArrays:
    skill_keys = list(skill_keys or SKILL_KEYS)
    if z_keys is None:
        # collect the union of covariate names, sorted for determinism
        keys: set[str] = set()
        for t in trajs:
            for s in t.steps:
                keys.update(s.z.keys())
        z_keys = sorted(keys)

    agent_ids = [a.agent_id for a in agents]
    a_index = {aid: i for i, aid in enumerate(agent_ids)}
    task_types = sorted({t.task_type for t in trajs})
    tt_index = {tt: i for i, tt in enumerate(task_types)}

    sk_index = {k: i for i, k in enumerate(skill_keys)}
    rows_y, rows_a, rows_t, rows_tt, rows_q = [], [], [], [], []
    rows_e, rows_z, rows_pf, rows_si, rows_txt = [], [], [], [], []
    traj_ids, traj_a, traj_tt = [], [], []

    emb_dim: int | None = None
    for ti, traj in enumerate(trajs):
        traj_ids.append(traj.traj_id)
        traj_a.append(a_index[traj.agent_id])
        traj_tt.append(tt_index[traj.task_type])
        for s in traj.steps:
            q = np.zeros(len(skill_keys))
            for sk in s.q_skills:
                q[sk_index[sk]] = 1.0
            if q.sum() == 0:
                raise ValueError(f"step without skills in {traj.traj_id}")
            if s.embedding is None:
                raise ValueError(
                    f"step without embedding in {traj.traj_id}; run the "
                    "embedding stage before building arrays")
            if emb_dim is None:
                emb_dim = len(s.embedding)
            rows_y.append(float(s.y))
            rows_a.append(a_index[traj.agent_id])
            rows_t.append(ti)
            rows_tt.append(tt_index[traj.task_type])
            rows_q.append(q)
            rows_e.append(np.asarray(s.embedding, dtype=np.float64))
            rows_z.append(np.array([float(s.z.get(k, 0.0)) for k in z_keys]))
            rows_pf.append(1.0 if s.prev_failed else 0.0)
            rows_si.append(s.index)
            rows_txt.append(s.text)

    q = np.stack(rows_q)
    qn = q / np.sqrt(np.clip(q.sum(axis=1, keepdims=True), 1.0, None))
    return ModelArrays(
        y=np.asarray(rows_y),
        agent_idx=np.asarray(rows_a, dtype=np.int64),
        traj_idx=np.asarray(rows_t, dtype=np.int64),
        task_type_idx=np.asarray(rows_tt, dtype=np.int64),
        q=q,
        qn=qn,
        emb=np.stack(rows_e),
        z=np.stack(rows_z) if z_keys else np.zeros((len(rows_y), 0)),
        prev_fail=np.asarray(rows_pf),
        step_index=np.asarray(rows_si, dtype=np.int64),
        agent_ids=agent_ids,
        task_types=task_types,
        traj_ids=traj_ids,
        traj_agent_idx=np.asarray(traj_a, dtype=np.int64),
        traj_type_idx=np.asarray(traj_tt, dtype=np.int64),
        agent_features=agent_feature_matrix(agents),
        skill_keys=skill_keys,
        z_keys=list(z_keys),
        step_text=rows_txt,
    )
