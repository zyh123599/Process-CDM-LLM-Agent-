"""M3: the process-skill taxonomy (K = 10, per-scenario subsets allowed).

The canonical human-facing coding manual (definitions, positive/negative
examples, boundary rules, verifiable-signal mapping) lives in
``docs/skill_codebook.md``; this module is its machine-readable counterpart.
Keys are stable identifiers — trajectories on disk reference these strings.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Skill:
    key: str
    name_zh: str
    name_en: str
    definition: str


SKILLS: list[Skill] = [
    Skill("req_understanding", "需求理解", "Requirement understanding",
          "从任务描述/用户消息中提取目标、约束与验收条件,不遗漏、不虚构。"),
    Skill("planning", "规划分解", "Planning & decomposition",
          "把目标拆成可执行、有序、可验证的子步骤,并在信息更新时调整计划。"),
    Skill("tool_selection", "工具选择", "Tool selection",
          "在可用工具集中选出与当前子目标匹配的工具(含'不该调用工具'的判断)。"),
    Skill("param_construction", "参数构造", "Parameter construction",
          "按 schema 构造合法、语义正确的调用参数(类型、格式、取值来源正确)。"),
    Skill("env_observation", "环境观察", "Environment observation",
          "正确读取并解释环境返回(API 字段、文件内容、报错信息),不误读。"),
    Skill("state_tracking", "状态/约束追踪", "State & constraint tracking",
          "在多步执行中维持对环境状态与任务约束的正确信念(如余额、库存、前置条件)。"),
    Skill("code_editing", "代码编辑", "Code editing",
          "定位正确文件/位置并做出语法正确、语义匹配意图的编辑。"),
    Skill("testing_verification", "测试与验证", "Testing & verification",
          "主动运行/构造检验手段确认结果正确,而非声称完成。"),
    Skill("error_recovery", "错误诊断与恢复", "Error diagnosis & recovery",
          "报错后正确定位原因并采取有效修复动作,而非重试同一错误或放弃。"),
    Skill("long_memory", "长程记忆保持", "Long-horizon memory",
          "在长轨迹中保持并正确使用早期获得的关键信息(不遗忘、不混淆)。"),
]

SKILL_KEYS: list[str] = [s.key for s in SKILLS]

_INDEX = {s.key: i for i, s in enumerate(SKILLS)}


def skill_index(key: str) -> int:
    """Stable integer index of a skill key (raises KeyError on unknown)."""
    return _INDEX[key]
