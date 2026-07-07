"""P0-3 tests: GRU sequence baseline + LLM direct-prediction baseline."""

import numpy as np
import pytest

from process_cdm.diagnosis.dataset import build_arrays
from process_cdm.diagnosis.evaluate import compute_metrics, split_v1
from process_cdm.diagnosis.llm_baseline import LLMDirectPredictor
from process_cdm.diagnosis.neural import GRUSequenceBaseline, build_sequence_tensors
from process_cdm.population import build_population, select_pilot_subset
from process_cdm.simulation.synthetic import SyntheticWorld, WorldConfig


@pytest.fixture(scope="module")
def small():
    agents = select_pilot_subset(build_population(), n=6, seed=0)
    world = SyntheticWorld(agents, WorldConfig(tasks_per_type=4, seed=0))
    arrays = build_arrays(world.generate(), agents)
    train_idx, test_idx = split_v1(arrays, test_frac=0.25, seed=0)
    return arrays, train_idx, test_idx


def test_sequence_tensors_roundtrip(small):
    arrays, *_ = small
    seq = build_sequence_tensors(arrays)
    rp = seq["row_pos"]
    # every row lands on a valid slot carrying its own label
    assert seq["valid"][rp[:, 0], rp[:, 1]].all()
    assert np.allclose(seq["y"][rp[:, 0], rp[:, 1]], arrays.y)
    # slots beyond a trajectory's length stay invalid
    assert seq["valid"].sum() == arrays.n_obs


def test_gru_beats_chance(small):
    arrays, train_idx, test_idx = small
    bl = GRUSequenceBaseline(steps=300, seed=0).fit(arrays, train_idx)
    p = bl.predict_proba(arrays, test_idx)
    assert p.shape == (len(test_idx),)
    assert np.isfinite(p).all() and (p > 0).all() and (p < 1).all()
    assert compute_metrics(arrays.y[test_idx], p)["auc"] > 0.55


def test_gru_no_label_leakage(small):
    """Flipping held-out labels must not change predictions: y is read only
    at training positions."""
    import copy
    arrays, train_idx, test_idx = small
    bl = GRUSequenceBaseline(steps=100, seed=0).fit(arrays, train_idx)
    p1 = bl.predict_proba(arrays, test_idx)

    flipped = copy.copy(arrays)
    flipped.y = arrays.y.copy()
    flipped.y[test_idx] = 1.0 - flipped.y[test_idx]
    bl2 = GRUSequenceBaseline(steps=100, seed=0).fit(flipped, train_idx)
    p2 = bl2.predict_proba(flipped, test_idx)
    assert np.allclose(p1, p2)


def test_llm_baseline_stub_and_cache(small, tmp_path):
    arrays, train_idx, test_idx = small
    calls = {"n": 0}

    def stub(prompt):
        calls["n"] += 1
        assert "P(success) =" in prompt
        return " 0.8"

    bl = LLMDirectPredictor(complete_fn=stub, cache_dir=tmp_path,
                            max_workers=1).fit(arrays, train_idx)
    idx = test_idx[:12]
    p = bl.predict_proba(arrays, idx)
    assert np.allclose(p, 0.8)
    first = calls["n"]
    assert first == len(idx)

    # second pass served from cache — no new completions
    p2 = bl.predict_proba(arrays, idx)
    assert np.allclose(p2, 0.8)
    assert calls["n"] == first


def test_llm_baseline_malformed_reply_falls_back(small, tmp_path):
    arrays, train_idx, test_idx = small
    bl = LLMDirectPredictor(complete_fn=lambda _: "no idea",
                            cache_dir=tmp_path, max_workers=1).fit(arrays, train_idx)
    p = bl.predict_proba(arrays, test_idx[:5])
    assert np.allclose(p, bl.pop_rate_)


def test_llm_prompt_contains_history(small):
    arrays, train_idx, _ = small
    bl = LLMDirectPredictor(complete_fn=lambda _: "0.5").fit(arrays, train_idx)
    # find a row deep in some trajectory
    r = int(np.where(arrays.step_index >= 3)[0][0])
    prompt = bl._prompt(arrays, r)
    assert "Previous steps in this trajectory:" in prompt
    assert "Task type:" in prompt and "Skills required:" in prompt
