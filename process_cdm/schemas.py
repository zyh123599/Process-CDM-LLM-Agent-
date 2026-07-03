"""Core data contracts shared by every module.

Design notes
------------
- A *step* is the atomic observation unit ("item response" in psychometric
  terms): one tool call / one file edit / one test run (research plan M2).
- ``Step.signals`` holds the raw programmatically-verified signals; ``Step.y``
  is the scalar outcome derived from them (0/1 for now, graded later).
- ``Step.q_skills`` stores skill *names* (strings) so trajectories stay
  readable on disk; conversion to binary q-vectors lives in
  :mod:`process_cdm.skills.qmatrix`.
- Everything serializes to plain JSON (one trajectory per JSONL line) so the
  corpus can be collected once and reused everywhere (risk plan R1).
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator


# ---------------------------------------------------------------------------
# Agent specification (M1)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BudgetSpec:
    """Fairness budget attached to every agent (experiment R3).

    All agents in a comparison run share identical caps so that measured
    differences reflect capability, not resources.
    """

    max_tokens_per_task: int = 16_384
    max_tool_calls_per_task: int = 30

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class AgentSpec:
    """One agent variant from the combinatorial population (M1).

    ``agent_id`` is deterministic given the component combination, so the
    same config always maps to the same id across runs.
    """

    agent_id: str
    backbone: str            # e.g. "qwen2.5-7b"
    planner: str             # "none" | "plan_then_act"
    reflection: str          # "none" | "reflexion"
    toolset: str             # "full" | "reduced"
    memory: str              # "none" | "scratchpad"
    cost_per_1k_tokens: float = 0.0   # USD, for cost-aware routing (M5)
    is_api: bool = False              # closed-source API backbone?
    budget: BudgetSpec = field(default_factory=BudgetSpec)

    @property
    def components(self) -> dict[str, str]:
        return {
            "backbone": self.backbone,
            "planner": self.planner,
            "reflection": self.reflection,
            "toolset": self.toolset,
            "memory": self.memory,
        }

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "AgentSpec":
        d = dict(d)
        d["budget"] = BudgetSpec(**d.get("budget", {}))
        return cls(**d)


# ---------------------------------------------------------------------------
# Step & trajectory (M2)
# ---------------------------------------------------------------------------

@dataclass
class Step:
    """One atomic, verifiable action inside a trajectory.

    Attributes
    ----------
    index:
        0-based position within the trajectory.
    action_type:
        Coarse action label used for step segmentation, e.g. ``tool_call``,
        ``file_edit``, ``run_tests``, ``plan``, ``observe``.
    text:
        The step's textual content (agent message / tool call rendering).
        Used for embedding-informed item parameters (M4 item layer).
    q_skills:
        Names of process skills this step exercises (M3 taxonomy keys).
    y:
        Verified outcome in [0, 1]. Binary for phase-1 pilot.
    signals:
        Raw verifiable signals, e.g. ``{"tool_choice_correct": true,
        "args_schema_valid": false}``. ``y`` is derived from these by the
        scenario's verifier; keeping both preserves auditability.
    judge_source:
        "program" when programmatically verified, "llm_judge" for the small
        residual set that needs an LLM judge (reported separately, M2).
    z:
        Environment covariates at execution time, e.g.
        ``{"context_len_frac": 0.42, "tool_flaky": 0.0}`` (M4 item layer).
    prev_failed:
        Whether the immediately preceding step failed (cascade covariate,
        M4 dependency layer).
    embedding:
        Optional pre-computed text embedding for the item layer.
    """

    index: int
    action_type: str
    text: str
    q_skills: list[str]
    y: float
    signals: dict[str, bool] = field(default_factory=dict)
    judge_source: str = "program"
    z: dict[str, float] = field(default_factory=dict)
    prev_failed: bool = False
    tool_name: str | None = None
    embedding: list[float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Step":
        return cls(**d)


@dataclass
class Trajectory:
    """One agent × one task execution record (the "testlet")."""

    traj_id: str
    agent_id: str
    task_id: str
    task_type: str
    steps: list[Step] = field(default_factory=list)
    success: bool | None = None          # end-to-end task outcome
    terminated_early: bool = False       # aborted after cascading failures
    tokens_used: int = 0
    tool_calls_used: int = 0
    meta: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.steps)

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Trajectory":
        d = dict(d)
        d["steps"] = [Step.from_dict(s) for s in d.get("steps", [])]
        return cls(**d)


# ---------------------------------------------------------------------------
# JSONL corpus IO
# ---------------------------------------------------------------------------

def save_trajectories(trajs: Iterable[Trajectory], path: str | Path) -> int:
    """Write trajectories as JSONL (one per line). Returns count written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for t in trajs:
            f.write(json.dumps(t.to_dict(), ensure_ascii=False) + "\n")
            n += 1
    return n


def load_trajectories(path: str | Path) -> Iterator[Trajectory]:
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield Trajectory.from_dict(json.loads(line))


def save_agent_specs(specs: Iterable[AgentSpec], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for s in specs:
            f.write(json.dumps(s.to_dict(), ensure_ascii=False) + "\n")
            n += 1
    return n


def load_agent_specs(path: str | Path) -> list[AgentSpec]:
    out = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(AgentSpec.from_dict(json.loads(line)))
    return out
