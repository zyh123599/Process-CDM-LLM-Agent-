"""M1: combinatorial agent population construction.

backbone × planner × reflection × toolset × memory → 60–100 variants.

Full default grid: 5 × 2 × 2 × 2 × 2 = 80 variants (within the target
range). The builder also emits the component *feature vector* used by the
M4 ability layer as prior covariates ("has reflection" shifts the prior on
error-recovery mastery, etc.), and a max-coverage pilot subset for the
10-agent pilot (risk plan R5: estimate unit cost before full collection).
"""

from __future__ import annotations

import itertools
from typing import Sequence

import numpy as np

from ..schemas import AgentSpec, BudgetSpec

# backbone -> (cost per 1k tokens USD, is_api). Costs are rough planning
# figures for routing experiments; local backbones carry amortized GPU cost.
BACKBONES: dict[str, tuple[float, bool]] = {
    "qwen2.5-7b": (0.0004, False),
    "qwen2.5-14b": (0.0008, False),
    "llama-3.1-8b": (0.0005, False),
    "gpt-4o-mini": (0.0006, True),
    "deepseek-v3": (0.0011, True),
}

PLANNERS = ["none", "plan_then_act"]
REFLECTIONS = ["none", "reflexion"]
TOOLSETS = ["full", "reduced"]
MEMORIES = ["none", "scratchpad"]


def _agent_id(backbone: str, planner: str, reflection: str,
              toolset: str, memory: str) -> str:
    parts = [
        backbone.replace(".", "").replace("-", ""),
        "P1" if planner != "none" else "P0",
        "R1" if reflection != "none" else "R0",
        "T1" if toolset == "full" else "T0",
        "M1" if memory != "none" else "M0",
    ]
    return "-".join(parts)


def build_population(
    backbones: Sequence[str] | None = None,
    planners: Sequence[str] = PLANNERS,
    reflections: Sequence[str] = REFLECTIONS,
    toolsets: Sequence[str] = TOOLSETS,
    memories: Sequence[str] = MEMORIES,
    budget: BudgetSpec | None = None,
    max_api_variants: int | None = None,
) -> list[AgentSpec]:
    """Enumerate the feasible component grid into AgentSpecs.

    ``max_api_variants`` caps the number of closed-source-API variants to
    control cost (risk plan R5); API variants beyond the cap are dropped in
    a deterministic interleaved order that preserves component coverage.
    """
    backbones = list(backbones or BACKBONES.keys())
    budget = budget or BudgetSpec()
    specs: list[AgentSpec] = []
    for bb, pl, rf, ts, mem in itertools.product(
            backbones, planners, reflections, toolsets, memories):
        cost, is_api = BACKBONES[bb]
        specs.append(AgentSpec(
            agent_id=_agent_id(bb, pl, rf, ts, mem),
            backbone=bb, planner=pl, reflection=rf, toolset=ts, memory=mem,
            cost_per_1k_tokens=cost, is_api=is_api, budget=budget,
        ))
    if max_api_variants is not None:
        api = [s for s in specs if s.is_api]
        if len(api) > max_api_variants:
            keep = {s.agent_id for s in api[::max(1, len(api) // max_api_variants)][:max_api_variants]}
            specs = [s for s in specs if not s.is_api or s.agent_id in keep]
    ids = [s.agent_id for s in specs]
    assert len(ids) == len(set(ids)), "agent ids must be unique"
    return specs


# ---------------------------------------------------------------------------
# Component feature encoding (ability-layer prior covariates, M4)
# ---------------------------------------------------------------------------

def agent_feature_names(backbones: Sequence[str] | None = None) -> list[str]:
    backbones = list(backbones or BACKBONES.keys())
    return [f"backbone={b}" for b in backbones] + [
        "planner", "reflection", "toolset_full", "memory",
    ]


def agent_feature_vector(spec: AgentSpec,
                         backbones: Sequence[str] | None = None) -> np.ndarray:
    backbones = list(backbones or BACKBONES.keys())
    x = np.zeros(len(backbones) + 4, dtype=np.float64)
    x[backbones.index(spec.backbone)] = 1.0
    base = len(backbones)
    x[base + 0] = 1.0 if spec.planner != "none" else 0.0
    x[base + 1] = 1.0 if spec.reflection != "none" else 0.0
    x[base + 2] = 1.0 if spec.toolset == "full" else 0.0
    x[base + 3] = 1.0 if spec.memory != "none" else 0.0
    return x


def agent_feature_matrix(specs: Sequence[AgentSpec],
                         backbones: Sequence[str] | None = None) -> np.ndarray:
    if backbones is None:
        # grid backbones first (stable indices for the synthetic world's
        # B_true mapping), then any out-of-grid backbones (e.g. real
        # tau-bench agents) appended in sorted order
        extra = sorted({s.backbone for s in specs} - set(BACKBONES))
        backbones = list(BACKBONES) + extra
    return np.stack([agent_feature_vector(s, backbones) for s in specs])


# ---------------------------------------------------------------------------
# Pilot subset (10-agent pilot, month 1 milestone)
# ---------------------------------------------------------------------------

def select_pilot_subset(specs: Sequence[AgentSpec], n: int = 10,
                        seed: int = 0) -> list[AgentSpec]:
    """Greedy max-coverage selection of a small pilot population.

    Objective: cover as many distinct component *values* and pairwise
    component combinations as possible with n agents, so the pilot already
    exhibits skill-structure diversity (research plan M1).
    """
    rng = np.random.default_rng(seed)
    pool = list(specs)
    rng.shuffle(pool)

    def pairs(s: AgentSpec) -> set[tuple[str, str]]:
        items = sorted(s.components.items())
        out: set[tuple[str, str]] = set()
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                out.add((f"{items[i][0]}={items[i][1]}", f"{items[j][0]}={items[j][1]}"))
        return out

    chosen: list[AgentSpec] = []
    covered: set[tuple[str, str]] = set()
    while pool and len(chosen) < n:
        best = max(pool, key=lambda s: len(pairs(s) - covered))
        chosen.append(best)
        covered |= pairs(best)
        pool.remove(best)
    return chosen
