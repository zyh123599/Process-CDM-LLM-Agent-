"""M2: scenario interface, step segmentation contract, verifiable signals.

Scenario priority (risk plan R1): τ-bench / BFCL-style tool-calling first
(light, programmatically verifiable), SWE-bench Lite second, WebArena only
in phase 2. Real adapters implement :class:`Scenario`; until they land, the
synthetic world (:mod:`process_cdm.simulation.synthetic`) produces
schema-identical trajectories so the whole downstream pipeline is exercised.

Step segmentation rule (action granularity): one tool call / one file edit /
one test run = one step.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from ..schemas import AgentSpec, Trajectory


@dataclass(frozen=True)
class TaskInstance:
    task_id: str
    task_type: str
    description: str
    meta: dict[str, Any] = field(default_factory=dict)


class Scenario(abc.ABC):
    """A task environment that yields verifiable, step-segmented trajectories."""

    name: str = "abstract"

    @abc.abstractmethod
    def list_tasks(self) -> Sequence[TaskInstance]:
        ...

    @abc.abstractmethod
    def run(self, agent: AgentSpec, task: TaskInstance, seed: int = 0) -> Trajectory:
        """Execute one agent on one task, returning a segmented, verified
        trajectory. Implementations MUST populate per-step ``signals``,
        ``y``, ``z`` and respect ``agent.budget`` (R3 fairness)."""
        ...


# ---------------------------------------------------------------------------
# Verifiable per-step signal registry (M2 checklist)
# ---------------------------------------------------------------------------
# Each entry: signal name -> human description. Concrete adapters register a
# checker producing bool given (step context). LLM-judge signals must set
# Step.judge_source = "llm_judge" so they can be reported separately and
# spot-checked (research plan M2).

SIGNAL_CHECKS: dict[str, str] = {
    "tool_choice_correct": "所选工具与当前子目标匹配(对照任务规范可判定)",
    "args_schema_valid": "调用参数通过 JSON-schema 校验",
    "args_semantics_correct": "参数取值与任务上下文一致(如订单号来自上文)",
    "response_field_hit": "API 返回字段命中预期(τ-bench/BFCL 式判定)",
    "file_located_correct": "编辑定位到 oracle 文件/位置(SWE-bench 式判定)",
    "diff_applies_and_compiles": "补丁可应用且编译/静态检查通过",
    "tests_pass": "指定测试通过",
    "error_recovered": "上一步报错后本步是否消除该错误",
    "constraint_maintained": "领域约束保持(余额非负、库存一致等)",
    "memory_reference_correct": "对早期关键信息的引用正确(长程记忆)",
}


def derive_step_outcome(signals: dict[str, bool],
                        required: Sequence[str] | None = None,
                        weights: dict[str, float] | None = None) -> float:
    """Collapse raw signals into the scalar step outcome y ∈ [0, 1].

    Default policy: conjunction over the signals present (binary y) —
    conservative and auditable. ``weights`` switches to a graded score for
    the graded-response observation model later.
    """
    keys = list(required) if required else list(signals.keys())
    if not keys:
        raise ValueError("cannot derive outcome from empty signal set")
    if weights:
        total = sum(weights.get(k, 0.0) for k in keys)
        if total <= 0:
            raise ValueError("weights must have positive mass on used signals")
        return sum(weights.get(k, 0.0) * float(bool(signals.get(k, False)))
                   for k in keys) / total
    return 1.0 if all(bool(signals.get(k, False)) for k in keys) else 0.0


# Adapter integration points (tracked work, phase 1):
#   scenarios/taubench.py   — τ-bench retail/airline tool-calling adapter
#   scenarios/bfcl.py       — Berkeley Function Calling Leaderboard adapter
#   scenarios/swebench.py   — SWE-bench Lite adapter (file_edit/test steps)
# Each adapter maps env feedback onto SIGNAL_CHECKS keys and honors
# AgentSpec.budget caps.

_ADAPTER_TODO: tuple[str, ...] = ("taubench", "bfcl", "swebench_lite")


def available_adapters() -> list[str]:
    """Names of scenario adapters shipped in this package (none yet — the
    synthetic world stands in until real adapters land)."""
    return []


StepChecker = Callable[..., bool]
