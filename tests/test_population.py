from process_cdm.population import (agent_feature_matrix, agent_feature_names,
                                    build_population, select_pilot_subset)


def test_full_grid_size_and_uniqueness():
    specs = build_population()
    assert len(specs) == 80  # 5 x 2 x 2 x 2 x 2, within the 60-100 target
    assert len({s.agent_id for s in specs}) == len(specs)


def test_feature_matrix_shape():
    specs = build_population()
    X = agent_feature_matrix(specs)
    assert X.shape == (80, len(agent_feature_names()))
    # backbone one-hot sums to 1
    assert (X[:, :5].sum(axis=1) == 1).all()


def test_pilot_subset_coverage():
    specs = build_population()
    pilot = select_pilot_subset(specs, n=10, seed=0)
    assert len(pilot) == 10
    # pilot should cover every component dimension's values
    for dim in ["planner", "reflection", "toolset", "memory"]:
        assert len({getattr(s, dim) for s in pilot}) == 2, dim
    assert len({s.backbone for s in pilot}) == 5


def test_api_variant_cap():
    specs = build_population(max_api_variants=8)
    assert sum(1 for s in specs if s.is_api) <= 8
    assert sum(1 for s in specs if not s.is_api) == 48  # locals untouched
