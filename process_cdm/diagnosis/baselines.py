"""Baseline predictors for V1–V3 (research plan §6, "对照模型族").

Every baseline sees exactly the same training rows as the CDM and predicts
P(y=1) for arbitrary rows. The contextual baselines get per-(agent, skill)
interaction features — i.e. the *flat memory* parameterization the research
plan attributes to bandit-style routers — so the comparison isolates the
value of the factorized, pooled ability structure rather than feature access.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge

from .dataset import ModelArrays


class BaselinePredictor:
    name: str = "abstract"

    def fit(self, arrays: ModelArrays, train_idx: np.ndarray) -> "BaselinePredictor":
        raise NotImplementedError

    def predict_proba(self, arrays: ModelArrays, idx: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class GlobalSuccessRate(BaselinePredictor):
    """Per-agent overall success rate with Laplace smoothing."""

    name = "global_sr"

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def fit(self, arrays, train_idx):
        y, a = arrays.y[train_idx], arrays.agent_idx[train_idx]
        self.pop_rate_ = (y.sum() + self.alpha) / (len(y) + 2 * self.alpha)
        self.rate_ = np.full(arrays.n_agents, self.pop_rate_)
        for ai in range(arrays.n_agents):
            m = a == ai
            if m.any():
                self.rate_[ai] = (y[m].sum() + self.alpha) / (m.sum() + 2 * self.alpha)
        return self

    def predict_proba(self, arrays, idx):
        return self.rate_[arrays.agent_idx[idx]]


class TaskTypeSuccessRate(BaselinePredictor):
    """Per-(agent, task type) success rate — the flat memory that cannot
    generalize to unseen task types (falls back agent-global → population)."""

    name = "tasktype_sr"

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def fit(self, arrays, train_idx):
        y = arrays.y[train_idx]
        a = arrays.agent_idx[train_idx]
        tt = arrays.task_type_idx[train_idx]
        A, TT = arrays.n_agents, len(arrays.task_types)
        self.global_ = GlobalSuccessRate(self.alpha).fit(arrays, train_idx)
        self.rate_ = np.full((A, TT), np.nan)
        for ai in range(A):
            for ti in range(TT):
                m = (a == ai) & (tt == ti)
                if m.any():
                    self.rate_[ai, ti] = (y[m].sum() + self.alpha) / (m.sum() + 2 * self.alpha)
        return self

    def predict_proba(self, arrays, idx):
        p = self.rate_[arrays.agent_idx[idx], arrays.task_type_idx[idx]]
        fallback = self.global_.predict_proba(arrays, idx)
        return np.where(np.isnan(p), fallback, p)


def _contextual_features(arrays: ModelArrays, idx: np.ndarray) -> np.ndarray:
    """[agent one-hot | q | z | prev_fail | agent x q interactions]."""
    a = arrays.agent_idx[idx]
    A = arrays.n_agents
    onehot = np.zeros((len(idx), A))
    onehot[np.arange(len(idx)), a] = 1.0
    q = arrays.q[idx]
    inter = (onehot[:, :, None] * q[:, None, :]).reshape(len(idx), -1)
    return np.hstack([onehot, q, arrays.z[idx],
                      arrays.prev_fail[idx].reshape(-1, 1), inter])


class ContextualLogistic(BaselinePredictor):
    """Flat contextual model (strongest non-factorized baseline)."""

    name = "contextual_logistic"

    def __init__(self, C: float = 1.0):
        self.C = C

    def fit(self, arrays, train_idx):
        Xtr = _contextual_features(arrays, train_idx)
        ytr = arrays.y[train_idx]
        if len(np.unique(ytr)) < 2:
            self.const_ = float(np.clip(ytr.mean(), 1e-3, 1 - 1e-3))
            self.clf_ = None
            return self
        self.const_ = None
        self.clf_ = LogisticRegression(C=self.C, max_iter=3000)
        self.clf_.fit(Xtr, ytr)
        return self

    def predict_proba(self, arrays, idx):
        if self.clf_ is None:
            return np.full(len(idx), self.const_)
        return self.clf_.predict_proba(_contextual_features(arrays, idx))[:, 1]


class LinUCBRidge(BaselinePredictor):
    """LinUCB-style value estimate: ridge regression of reward on the same
    contextual features (the point estimate a LinUCB router would act on)."""

    name = "linucb_ridge"

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def fit(self, arrays, train_idx):
        self.reg_ = Ridge(alpha=self.alpha)
        self.reg_.fit(_contextual_features(arrays, train_idx), arrays.y[train_idx])
        return self

    def predict_proba(self, arrays, idx):
        return np.clip(self.reg_.predict(_contextual_features(arrays, idx)), 0.0, 1.0)


class EmbeddingMatch(BaselinePredictor):
    """Per-agent success/failure embedding direction + Platt calibration.

    The per-agent direction is shrunk toward the population direction by
    sample size, w = m / (m + shrink_m0). Without shrinkage the baseline
    is non-monotone in data: with 0 rows an agent inherits the
    well-estimated population direction (V2 n=0 AUC 0.711 on the full
    synthetic run), but a handful of rows used to *replace* it with a
    noisy high-dimensional own-direction and AUC collapsed to 0.546 at
    n=5 (execution doc v2, P0-2 anomaly B). shrink_m0=200 also improves
    V1 (all-agents-seen) AUC, so the shrinkage strictly strengthens the
    baseline rather than handicapping it."""

    name = "embedding_match"

    def __init__(self, shrink_m0: float = 200.0):
        self.shrink_m0 = shrink_m0

    def fit(self, arrays, train_idx):
        y, a = arrays.y[train_idx], arrays.agent_idx[train_idx]
        emb = arrays.emb[train_idx]
        A, E = arrays.n_agents, emb.shape[1]
        self.dir_ = np.zeros((A, E))
        self.bias_ = np.zeros(A)
        pop_dir = (emb[y == 1].mean(axis=0) if (y == 1).any() else np.zeros(E)) - \
                  (emb[y == 0].mean(axis=0) if (y == 0).any() else np.zeros(E))
        pop_rate = y.mean() if len(y) else 0.5
        pop_bias = _logit(float(np.clip(pop_rate, 0.02, 0.98)))
        for ai in range(A):
            m = a == ai
            if not m.any():
                self.dir_[ai], self.bias_[ai] = pop_dir, pop_bias
                continue
            ok, bad = m & (y == 1), m & (y == 0)
            d = (emb[ok].mean(axis=0) if ok.any() else np.zeros(E)) - \
                (emb[bad].mean(axis=0) if bad.any() else np.zeros(E))
            if np.linalg.norm(d) == 0:
                d = pop_dir
            w = m.sum() / (m.sum() + self.shrink_m0)
            self.dir_[ai] = (1.0 - w) * pop_dir + w * d
            own_bias = _logit(float(np.clip(y[m].mean(), 0.02, 0.98)))
            self.bias_[ai] = (1.0 - w) * pop_bias + w * own_bias
        score = self._raw(arrays, train_idx)
        self.platt_ = LogisticRegression(max_iter=1000)
        if len(np.unique(y)) < 2:
            self.platt_ = None
            self.const_ = float(np.clip(y.mean(), 1e-3, 1 - 1e-3))
        else:
            self.platt_.fit(score.reshape(-1, 1), y)
        return self

    def _raw(self, arrays, idx):
        a = arrays.agent_idx[idx]
        return np.einsum("ne,ne->n", arrays.emb[idx], self.dir_[a]) + self.bias_[a]

    def predict_proba(self, arrays, idx):
        if self.platt_ is None:
            return np.full(len(idx), self.const_)
        return self.platt_.predict_proba(self._raw(arrays, idx).reshape(-1, 1))[:, 1]


def _logit(p: float) -> float:
    p = float(np.clip(p, 1e-6, 1 - 1e-6))
    return float(np.log(p / (1 - p)))


def default_baselines() -> list[BaselinePredictor]:
    from .neural import GRUSequenceBaseline  # here to avoid a cycle
    return [
        GlobalSuccessRate(),
        TaskTypeSuccessRate(),
        LinUCBRidge(),
        ContextualLogistic(),
        EmbeddingMatch(),
        GRUSequenceBaseline(),
    ]
