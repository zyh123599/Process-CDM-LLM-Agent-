import numpy as np

from process_cdm.diagnosis.dataset import build_arrays
from process_cdm.population import build_population, select_pilot_subset
from process_cdm.simulation.synthetic import (HELDOUT_TASK_TYPES, TASK_TYPES,
                                              SyntheticWorld, WorldConfig)


def _small_world(n_agents=6, tasks_per_type=3, seed=0):
    agents = select_pilot_subset(build_population(), n=n_agents, seed=seed)
    world = SyntheticWorld(agents, WorldConfig(tasks_per_type=tasks_per_type, seed=seed))
    return agents, world


def test_generation_shapes_and_schema():
    agents, world = _small_world()
    trajs = world.generate()
    assert len(trajs) == len(agents) * len(TASK_TYPES) * 3
    arr = build_arrays(trajs, agents)
    assert arr.n_agents == len(agents)
    assert arr.q.shape[1] == 10 and arr.emb.shape[1] == 16
    assert set(np.unique(arr.y)) <= {0.0, 1.0}
    assert arr.z.shape[1] == 2
    # prev_fail consistency: first step of each trajectory never has prev_fail
    first_steps = arr.step_index == 0
    assert (arr.prev_fail[first_steps] == 0).all()


def test_cascade_effect_present():
    """Empirically, steps after a failure succeed less often (lambda > 0)."""
    agents, world = _small_world(n_agents=8, tasks_per_type=6)
    arr = build_arrays(world.generate(), agents)
    p_after_fail = arr.y[arr.prev_fail == 1].mean()
    p_after_ok = arr.y[arr.prev_fail == 0].mean()
    assert p_after_fail < p_after_ok - 0.05


def test_component_design_shows_in_ground_truth():
    agents, world = _small_world(n_agents=10)
    gt = world.ground_truth()
    ski = gt["skill_keys"].index("error_recovery")
    has_r = np.array([a.reflection != "none" for a in agents])
    if has_r.any() and (~has_r).any():
        assert gt["theta_true"][has_r, ski].mean() > gt["theta_true"][~has_r, ski].mean()


def test_heldout_types_defined():
    assert set(HELDOUT_TASK_TYPES) <= set(TASK_TYPES)
