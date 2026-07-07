"""P0-2 regression tests for the two V2 cold-start anomalies (execution doc v2).

Anomaly A — CDM AUC flat from n=0 to n=20 while theta recovery improves.
    Verified NOT to be a dead posterior-update path: feeding a new agent's
    trajectories into inference does change its predictive distribution
    (test below). The flat pooled AUC is an arithmetic property of the
    synthetic world: covariates already explain most of theta
    (no_covariates ablation costs only -0.006 AUC on V2_n0), the residual
    individual deviation has sd theta_indiv_sd=0.30 while the item side of
    eta (embedding difficulty, testlet, cascade) has sd > 1, so even a
    perfectly learned individual deviation moves pooled step-level AUC by
    < 0.01. See docs/v2_anomalies.md.

Anomaly B — strongest baseline AUC dropping from n=0 (0.711) to n=5 (0.597).
    Root cause: EmbeddingMatch replaced the well-estimated population
    success/failure direction with a per-agent direction estimated from a
    handful of steps in 16-d space (no pooling). Fixed by shrinking the
    per-agent direction toward the population one with weight
    m / (m + shrink_m0). The remaining mild dips of the one-hot contextual
    baselines are the expected no-pooling degradation those baselines exist
    to demonstrate, and are documented rather than "fixed".
"""

import numpy as np
import pytest

from process_cdm.diagnosis.baselines import EmbeddingMatch
from process_cdm.diagnosis.dataset import build_arrays
from process_cdm.diagnosis.evaluate import compute_metrics, split_v2
from process_cdm.diagnosis.model import DiagnosisModel, ModelConfig
from process_cdm.population import build_population, select_pilot_subset
from process_cdm.simulation.synthetic import SyntheticWorld, WorldConfig


@pytest.fixture(scope="module")
def world_arrays():
    agents = select_pilot_subset(build_population(), n=8, seed=0)
    world = SyntheticWorld(agents, WorldConfig(tasks_per_type=5, seed=0))
    arrays = build_arrays(world.generate(), agents)
    return world, arrays


def test_posterior_update_changes_prediction(world_arrays):
    """New-agent trajectories fed into inference must change that agent's
    predictive distribution (rules out 'posterior update never reaches the
    likelihood' as the cause of the flat V2 AUC)."""
    _, arrays = world_arrays
    cfg = ModelConfig(svi_steps=1200, n_posterior_samples=100, seed=0)

    tr0, te0, new0 = split_v2(arrays, 0, seed=0)
    trN, teN, newN = split_v2(arrays, 10, seed=0)
    assert (new0 == newN).all()          # same rng -> same new-agent set
    common = np.intersect1d(te0, teN)    # held-out rows shared by both splits
    assert len(common) > 100

    p0 = DiagnosisModel(cfg).fit(arrays, tr0).predict_proba(arrays, common)
    pN = DiagnosisModel(cfg).fit(arrays, trN).predict_proba(arrays, common)

    # observed on this seed: mean |dp| ~ 0.021, max ~ 0.066
    assert np.abs(p0 - pN).mean() > 0.005
    assert np.abs(p0 - pN).max() > 0.02


def test_v2_baseline_monotonic_or_documented(world_arrays):
    """EmbeddingMatch with sample-size shrinkage must not collapse when a
    few trajectories arrive (anomaly B): AUC at small n stays within a
    documented tolerance of the n=0 population-fallback AUC."""
    _, arrays = world_arrays

    aucs = {}
    for n_keep in (0, 5, 10):
        tr, te, _ = split_v2(arrays, n_keep, seed=0)
        bl = EmbeddingMatch().fit(arrays, tr)
        aucs[n_keep] = compute_metrics(arrays.y[te], bl.predict_proba(arrays, te))["auc"]

    # pre-fix this dropped by ~0.17 at n=5 on the full run; with shrinkage
    # a small dip from test-set composition noise is tolerated, a collapse
    # is not.
    for n_keep in (5, 10):
        assert aucs[n_keep] > aucs[0] - 0.05, aucs


def test_embedding_match_shrinkage_mechanics(world_arrays):
    """Zero-data agents use exactly the population direction; few-shot
    agents stay close to it instead of jumping to a noisy own-direction."""
    _, arrays = world_arrays
    tr, _, new_mask = split_v2(arrays, 2, seed=0)
    bl = EmbeddingMatch().fit(arrays, tr)

    # population direction, recomputed the same way fit() does
    y, emb = arrays.y[tr], arrays.emb[tr]
    pop_dir = emb[y == 1].mean(axis=0) - emb[y == 0].mean(axis=0)

    def cos(u, v):
        return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))

    counts = np.bincount(arrays.agent_idx[tr], minlength=arrays.n_agents)
    for ai in np.where(new_mask)[0]:
        if counts[ai] == 0:
            assert np.allclose(bl.dir_[ai], pop_dir)
        else:
            # w = m/(m+50) with m ~ tens of steps => still pop-dominated
            assert cos(bl.dir_[ai], pop_dir) > 0.5
