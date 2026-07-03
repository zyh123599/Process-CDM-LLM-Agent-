"""Fast end-to-end smoke test of the M4 model + baselines + router.

Small data / few SVI steps: asserts the machinery runs, produces finite,
better-than-chance predictions, and exposes posteriors — NOT publication
metrics (those come from scripts/run_pilot.py).
"""

import numpy as np
import pytest

from process_cdm.diagnosis.baselines import default_baselines
from process_cdm.diagnosis.dataset import build_arrays
from process_cdm.diagnosis.evaluate import compute_metrics, split_v1, split_v3
from process_cdm.diagnosis.model import DiagnosisModel, ModelConfig
from process_cdm.population import build_population, select_pilot_subset
from process_cdm.routing import ProfileRouter, select_probe_steps
from process_cdm.simulation.synthetic import (HELDOUT_TASK_TYPES,
                                              SyntheticWorld, WorldConfig)


@pytest.fixture(scope="module")
def fitted():
    agents = select_pilot_subset(build_population(), n=6, seed=0)
    world = SyntheticWorld(agents, WorldConfig(tasks_per_type=4, seed=0))
    arrays = build_arrays(world.generate(), agents)
    train_idx, test_idx = split_v1(arrays, test_frac=0.25, seed=0)
    cfg = ModelConfig(svi_steps=800, n_posterior_samples=80, seed=0)
    model = DiagnosisModel(cfg).fit(arrays, train_idx)
    return agents, world, arrays, train_idx, test_idx, model


def test_fit_and_predict_better_than_chance(fitted):
    _, _, arrays, _, test_idx, model = fitted
    p = model.predict_proba(arrays, test_idx)
    assert np.isfinite(p).all() and (p > 0).all() and (p < 1).all()
    m = compute_metrics(arrays.y[test_idx], p)
    assert m["auc"] > 0.60


def test_theta_summary_shapes(fitted):
    agents, world, arrays, *_ , model = fitted
    mean, sd = model.theta_summary()
    assert mean.shape == (len(agents), arrays.n_skills)
    assert (sd > 0).all()


def test_theta_recovery_not_mirrored(fitted):
    """Regression guard for the slip/guess label-switching symmetry:
    (slip, guess, eta) -> (1-guess, 1-slip, -eta) leaves the likelihood
    invariant, so an unconstrained model can converge to a mirrored mode
    with NEGATED theta (predictions unaffected — only recovery exposes it).
    With slip/guess bounded below 0.5 the true mode is the only one; at
    smoke scale mean per-skill r ≈ 0.35, while a mirrored fit gives ≈ -0.35.
    """
    from process_cdm.diagnosis.evaluate import theta_recovery
    _, world, arrays, *_ , model = fitted
    rec = theta_recovery(world.ground_truth()["theta_true"],
                         model.theta_summary()[0])
    assert rec["mean_r"] > 0.15
    post = model.posterior
    assert float(post["slip"].mean() + post["guess"].mean()) < 1.0


def test_baselines_run(fitted):
    _, _, arrays, train_idx, test_idx, _ = fitted
    for bl in default_baselines():
        bl.fit(arrays, train_idx)
        p = bl.predict_proba(arrays, test_idx)
        assert p.shape == (len(test_idx),)
        assert np.isfinite(p).all()


def test_v3_split_excludes_types(fitted):
    _, _, arrays, *_ = fitted
    tr, te = split_v3(arrays, HELDOUT_TASK_TYPES)
    held = {arrays.task_types.index(t) for t in HELDOUT_TASK_TYPES}
    assert not set(np.unique(arrays.task_type_idx[tr])) & held
    assert set(np.unique(arrays.task_type_idx[te])) == held


def test_router_and_probes(fitted):
    agents, _, arrays, _, _, model = fitted
    q = np.zeros(arrays.n_skills)
    q[arrays.skill_keys.index("error_recovery")] = 1.0
    router = ProfileRouter(model, agents, mu_cost=0.0)
    decision = router.route(q, emb=np.zeros(arrays.emb.shape[1]),
                            z=np.zeros(arrays.z.shape[1]))
    assert decision.agent_id in {a.agent_id for a in agents}
    assert len(decision.ranking) == len(agents)
    assert 0.0 < decision.p_success < 1.0

    # probe selection prefers items loading on uncertain skills
    cq = np.eye(arrays.n_skills)
    cb = np.zeros(arrays.n_skills)
    sd = np.ones(arrays.n_skills) * 0.1
    sd[3] = 2.0
    picks = select_probe_steps(cq, cb, np.zeros(arrays.n_skills), sd, n_probes=3)
    assert picks[0] == 3
