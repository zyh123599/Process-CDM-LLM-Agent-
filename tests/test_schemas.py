import numpy as np

from process_cdm.schemas import (AgentSpec, BudgetSpec, Step, Trajectory,
                                 load_trajectories, save_trajectories)


def _traj() -> Trajectory:
    steps = [
        Step(index=0, action_type="tool_call", text="call search",
             q_skills=["tool_selection"], y=1.0,
             signals={"tool_choice_correct": True},
             z={"context_len_frac": 0.1, "tool_flaky": 0.0},
             prev_failed=False, tool_name="search", embedding=[0.1, -0.2]),
        Step(index=1, action_type="tool_call", text="bad args",
             q_skills=["param_construction"], y=0.0,
             signals={"args_schema_valid": False},
             z={"context_len_frac": 0.5, "tool_flaky": 1.0},
             prev_failed=False, tool_name="search", embedding=[0.0, 0.3]),
    ]
    return Trajectory(traj_id="t1", agent_id="a1", task_id="task#1",
                      task_type="api_orchestration", steps=steps,
                      success=False, terminated_early=False,
                      tokens_used=400, tool_calls_used=2)


def test_trajectory_roundtrip(tmp_path):
    path = tmp_path / "trajs.jsonl"
    n = save_trajectories([_traj()], path)
    assert n == 1
    back = list(load_trajectories(path))
    assert len(back) == 1
    t = back[0]
    assert t.agent_id == "a1" and len(t.steps) == 2
    assert t.steps[0].signals["tool_choice_correct"] is True
    assert np.isclose(t.steps[1].z["tool_flaky"], 1.0)


def test_agent_spec_roundtrip():
    spec = AgentSpec(agent_id="x", backbone="qwen2.5-7b", planner="none",
                     reflection="reflexion", toolset="full", memory="none",
                     cost_per_1k_tokens=0.0004, budget=BudgetSpec(1000, 5))
    back = AgentSpec.from_dict(spec.to_dict())
    assert back == spec
    assert back.budget.max_tool_calls_per_task == 5
