"""P1-1 misspecified worlds + P1-4 identifiability diagnostics (light tests)."""

import numpy as np
import pytest

from process_cdm.diagnosis.dataset import build_arrays
from process_cdm.diagnosis.identifiability_report import (
    identifiability_report, identifiability_stats, q_column_correlation)
from process_cdm.population import build_population, select_pilot_subset
from process_cdm.simulation.synthetic import SyntheticWorld, WorldConfig
from process_cdm.simulation.synthetic_misspecified import (
    FlatLogisticWorld, NoStructureWorld)


@pytest.fixture(scope="module")
def agents():
    return select_pilot_subset(build_population(), n=6, seed=0)


CFG = dict(tasks_per_type=3, seed=0)


def test_no_structure_world_removes_structure(agents):
    w = NoStructureWorld(agents, WorldConfig(**CFG))
    assert w.cfg.sigma_gamma == 0.0 and w.cfg.cascade_lambda == 0.0
    # abilities keep their spread but lose the component alignment
    base = SyntheticWorld(agents, WorldConfig(**CFG))
    assert not np.allclose(w.theta_true, base.theta_true)
    assert 0.5 * base.theta_true.std() < w.theta_true.std() < 2.0 * base.theta_true.std()
    arrays = build_arrays(w.generate(), agents)   # schema-valid end to end
    assert 0.05 < arrays.y.mean() < 0.95


def test_flat_logistic_world_ignores_latent_structure(agents):
    w = FlatLogisticWorld(agents, WorldConfig(**CFG))
    q = w.qmatrix.q_vector("edit_code")
    qn = q / np.sqrt(q.sum())
    emb = np.zeros(w.cfg.embedding_dim)
    z = np.zeros(2)
    p_g0 = w._step_prob(0, q, qn, emb, z, False, gamma=0.0)
    p_g2 = w._step_prob(0, q, qn, emb, z, False, gamma=2.0)
    assert p_g0 == p_g2            # no testlet effect in the mechanism
    # embeddings do not drive outcomes either
    p_e = w._step_prob(0, q, qn, emb + 5.0, z, False, gamma=0.0)
    assert p_e == p_g0
    arrays = build_arrays(w.generate(), agents)
    assert 0.05 < arrays.y.mean() < 0.95


def test_misspecified_worlds_deterministic(agents):
    a1 = build_arrays(NoStructureWorld(agents, WorldConfig(**CFG)).generate(), agents)
    a2 = build_arrays(NoStructureWorld(agents, WorldConfig(**CFG)).generate(), agents)
    assert np.array_equal(a1.y, a2.y)


def test_identifiability_stats_and_report(agents):
    arrays = build_arrays(
        SyntheticWorld(agents, WorldConfig(**CFG)).generate(), agents)
    s = identifiability_stats(arrays)
    K = arrays.n_skills
    assert s["corr"].shape == (K, K)
    assert np.allclose(np.diag(s["corr"]), 1.0)
    assert (s["obs_count"] > 0).all()
    assert s["gram_condition_number"] > 1.0

    report = identifiability_report(arrays)
    for key in arrays.skill_keys:
        assert key in report
    assert "condition number" in report


def test_q_column_correlation_identity():
    q = np.array([[1, 0], [1, 0], [0, 1], [0, 1]], dtype=float)
    c = q_column_correlation(q)
    assert np.allclose(np.diag(c), 1.0)
    assert c[0, 1] < -0.99   # perfectly anti-correlated columns
