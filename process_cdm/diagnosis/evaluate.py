"""Phase-1 validity experiments: splits, metrics, runners (V1 / V2 / V3).

Split semantics (research plan §6):

- V1 predictive validity: hold out random *steps* (default) or whole
  trajectories; every method trains on the rest.
- V2 cold-start validity: a subset of agents becomes "new" — only their
  first n ∈ {0, 5, 10, 20} trajectories stay in training; evaluate on the
  rest of *their* steps. n = 0 probes pure component-covariate transfer.
- V3 compositional transfer: all trajectories of held-out task types are
  test-only. Per-type success-rate memory structurally fails here; the
  factorized profile predicts through the q-vector.

Pre-registered success criterion: CDM ≥ strongest baseline on V1 with the
gap *widening* on V2/V3.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from .baselines import BaselinePredictor, default_baselines
from .dataset import ModelArrays
from .model import DiagnosisModel, ModelConfig


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    bins = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def compute_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    out = {
        "brier": float(brier_score_loss(y, p)),
        "logloss": float(log_loss(y, p, labels=[0.0, 1.0])),
        "ece": expected_calibration_error(y, p),
        "n": int(len(y)),
    }
    out["auc"] = float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan")
    return out


def theta_recovery(theta_true: np.ndarray, theta_est: np.ndarray,
                   agent_mask: np.ndarray | None = None) -> dict[str, float]:
    """Per-skill Pearson correlation between true and estimated profiles."""
    if agent_mask is not None:
        theta_true, theta_est = theta_true[agent_mask], theta_est[agent_mask]
    K = theta_true.shape[1]
    rs = []
    for k in range(K):
        t, e = theta_true[:, k], theta_est[:, k]
        if t.std() < 1e-9 or e.std() < 1e-9:
            rs.append(float("nan"))
        else:
            rs.append(float(np.corrcoef(t, e)[0, 1]))
    rs_arr = np.asarray(rs)
    return {
        "per_skill_r": rs,
        "mean_r": float(np.nanmean(rs_arr)),
        "min_r": float(np.nanmin(rs_arr)),
    }


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------

def split_v1(arrays: ModelArrays, test_frac: float = 0.2, unit: str = "step",
             seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Random step-level (default) or trajectory-level holdout."""
    rng = np.random.default_rng(seed)
    N = arrays.n_obs
    if unit == "step":
        test = np.zeros(N, dtype=bool)
        test[rng.random(N) < test_frac] = True
    elif unit == "trajectory":
        t_test = rng.random(arrays.n_trajs) < test_frac
        test = t_test[arrays.traj_idx]
    else:
        raise ValueError(unit)
    train_idx = np.where(~test)[0]
    test_idx = np.where(test)[0]
    return train_idx, test_idx


def split_v2(arrays: ModelArrays, n_keep_trajs: int, new_agent_frac: float = 0.3,
             seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cold-start split. Returns (train_idx, test_idx, new_agent_mask)."""
    rng = np.random.default_rng(seed)
    A = arrays.n_agents
    new_agents = np.zeros(A, dtype=bool)
    new_agents[rng.choice(A, size=max(1, int(round(new_agent_frac * A))),
                          replace=False)] = True

    keep_traj = np.ones(arrays.n_trajs, dtype=bool)
    for ai in np.where(new_agents)[0]:
        trajs_of_a = np.where(arrays.traj_agent_idx == ai)[0]
        rng.shuffle(trajs_of_a)
        drop = trajs_of_a[n_keep_trajs:]
        keep_traj[drop] = False

    in_train = keep_traj[arrays.traj_idx]
    train_idx = np.where(in_train)[0]
    # evaluate only on new agents' held-out steps
    is_new_row = new_agents[arrays.agent_idx]
    test_idx = np.where(~in_train & is_new_row)[0]
    return train_idx, test_idx, new_agents


def split_v3(arrays: ModelArrays, heldout_types: Sequence[str],
             ) -> tuple[np.ndarray, np.ndarray]:
    """Hold out entire task types (compositional transfer)."""
    held = {arrays.task_types.index(t) for t in heldout_types}
    is_held = np.isin(arrays.task_type_idx, list(held))
    return np.where(~is_held)[0], np.where(is_held)[0]


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------

@dataclass
class ExperimentResult:
    name: str
    metrics_by_method: dict[str, dict[str, float]]
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"name": self.name, "metrics": self.metrics_by_method,
                "extra": self.extra}


def _eval_methods(arrays: ModelArrays, train_idx: np.ndarray, test_idx: np.ndarray,
                  model_cfg: ModelConfig,
                  baselines: list[BaselinePredictor] | None = None,
                  marginalize_gamma: bool | None = None,
                  ) -> tuple[dict[str, dict[str, float]], DiagnosisModel]:
    y_test = arrays.y[test_idx]
    results: dict[str, dict[str, float]] = {}

    cdm = DiagnosisModel(model_cfg).fit(arrays, train_idx)
    p = cdm.predict_proba(arrays, test_idx, marginalize_gamma=marginalize_gamma)
    results["process_cdm"] = compute_metrics(y_test, p)

    for bl in (baselines if baselines is not None else default_baselines()):
        bl.fit(arrays, train_idx)
        results[bl.name] = compute_metrics(y_test, bl.predict_proba(arrays, test_idx))
    return results, cdm


def run_v1(arrays: ModelArrays, model_cfg: ModelConfig, test_frac: float = 0.2,
           unit: str = "step", seed: int = 0,
           theta_true: np.ndarray | None = None,
           baselines: list[BaselinePredictor] | None = None) -> ExperimentResult:
    train_idx, test_idx = split_v1(arrays, test_frac, unit, seed)
    metrics, cdm = _eval_methods(arrays, train_idx, test_idx, model_cfg,
                                 baselines=baselines)
    extra: dict = {"unit": unit, "n_train": len(train_idx), "n_test": len(test_idx)}
    if theta_true is not None:
        theta_est, _ = cdm.theta_summary()
        extra["theta_recovery"] = theta_recovery(theta_true, theta_est)
    return ExperimentResult("V1_heldout_prediction", metrics, extra)


def run_v2(arrays: ModelArrays, model_cfg: ModelConfig,
           n_keep_grid: Sequence[int] = (0, 5, 10, 20),
           new_agent_frac: float = 0.3, seed: int = 0,
           theta_true: np.ndarray | None = None,
           baselines: list[BaselinePredictor] | None = None) -> list[ExperimentResult]:
    out = []
    for n_keep in n_keep_grid:
        train_idx, test_idx, new_mask = split_v2(arrays, n_keep, new_agent_frac, seed)
        if len(test_idx) == 0:
            continue
        metrics, cdm = _eval_methods(arrays, train_idx, test_idx, model_cfg,
                                     baselines=baselines)
        extra: dict = {"n_keep_trajs": n_keep, "n_new_agents": int(new_mask.sum()),
                       "n_test": len(test_idx)}
        if theta_true is not None:
            theta_est, _ = cdm.theta_summary()
            extra["theta_recovery_new_agents"] = theta_recovery(
                theta_true, theta_est, agent_mask=new_mask)
        out.append(ExperimentResult(f"V2_coldstart_n{n_keep}", metrics, extra))
    return out


def run_v3(arrays: ModelArrays, model_cfg: ModelConfig,
           heldout_types: Sequence[str],
           theta_true: np.ndarray | None = None,
           baselines: list[BaselinePredictor] | None = None) -> ExperimentResult:
    train_idx, test_idx = split_v3(arrays, heldout_types)
    metrics, cdm = _eval_methods(arrays, train_idx, test_idx, model_cfg,
                                 marginalize_gamma=True, baselines=baselines)
    extra: dict = {"heldout_types": list(heldout_types), "n_test": len(test_idx)}
    if theta_true is not None:
        theta_est, _ = cdm.theta_summary()
        extra["theta_recovery"] = theta_recovery(theta_true, theta_est)
    return ExperimentResult("V3_compositional_transfer", metrics, extra)
