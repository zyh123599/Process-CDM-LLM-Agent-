"""P1-2: τ-bench adapter — historical trajectories -> Step schema.

Input format: the JSON files shipped in tau-bench's
``historical_trajectories/`` (and produced by its ``run.py``): a list of
``{task_id, reward, info.task.actions, traj, trial}`` where ``traj`` is an
OpenAI-style message list with assistant ``tool_calls`` and ``tool``
results.

## Step segmentation

One assistant tool call = one step (the M2 granularity rule). Assistant
free-text turns are not steps: their quality has no programmatic check
here and would put the observation layer on judge noise (that is the
SWE-bench problem, deferred to P2).

## Operationalized step ground truth (the hidden hard part)

y is the conjunction (``derive_step_outcome``) of the signals applicable
to the step, all programmatically checkable:

- ``args_schema_valid``   — arguments JSON-parse AND contain every
  required parameter AND no undeclared parameter AND JSON primitive types
  match the tool's schema (schemas imported offline from ``tau_bench``).
- ``response_field_hit``  — executing the call did not return a τ-bench
  error string (their tools answer ``"Error: ..."`` on any invalid
  operation — wrong id, exchanged non-delivered order, etc.).
- ``args_semantics_correct`` (WRITE tools only) — the call matches one of
  the task's ground-truth actions (name + normalized kwargs). τ-bench
  annotates every task with the exact write actions a correct resolution
  performs, which is precisely a step-level oracle for writes. Reads have
  no such oracle and are judged by the first two signals alone.

Known blind spots (documented for the κ audit, docs/taubench_step_labels.md):
a read that succeeds but is useless scores 1; a write the user later
cancels scores against the final annotation. Both are what the human
audit quantifies.

## Q-matrix (skills per step)

Tool-call steps always exercise ``tool_selection`` + ``param_construction``.
Read tools add ``env_observation`` (interpreting looked-up state), write
tools add ``state_tracking`` (acting consistently with tracked
constraints), ``think`` maps to ``planning``, ``calculate`` to
``param_construction`` only. A step issued right after a failed step with
the same tool adds ``error_recovery`` (retry-with-fix pattern).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from ..schemas import AgentSpec, Step, Trajectory
from .base import derive_step_outcome

TAUBENCH_REPO_DEFAULT = "/mnt/sdb/gm/zyh/tau-bench"

READ_PREFIXES = ("get_", "find_", "list_", "search_")
WRITE_PREFIXES = ("cancel_", "modify_", "exchange_", "return_", "update_",
                  "book_", "send_", "transfer_")


def tool_kind(name: str) -> str:
    if name == "think":
        return "think"
    if name == "calculate":
        return "calculate"
    if name.startswith(READ_PREFIXES):
        return "read"
    if name.startswith(WRITE_PREFIXES):
        return "write"
    return "other"


def skills_for(name: str, retry_after_failure: bool) -> list[str]:
    kind = tool_kind(name)
    if kind == "think":
        skills = ["planning"]
    elif kind == "calculate":
        skills = ["param_construction"]
    elif kind == "read":
        skills = ["tool_selection", "param_construction", "env_observation"]
    elif kind == "write":
        skills = ["tool_selection", "param_construction", "state_tracking"]
    else:
        skills = ["tool_selection", "param_construction"]
    if retry_after_failure and "error_recovery" not in skills:
        skills = skills + ["error_recovery"]
    return skills


# ---------------------------------------------------------------------------
# tool schemas (offline import from the tau-bench checkout)
# ---------------------------------------------------------------------------

def load_tool_schemas(domain: str,
                      repo: str = TAUBENCH_REPO_DEFAULT) -> dict[str, dict]:
    if repo not in sys.path:
        sys.path.insert(0, repo)
    if domain == "retail":
        from tau_bench.envs.retail.tools import ALL_TOOLS
    elif domain == "airline":
        from tau_bench.envs.airline.tools import ALL_TOOLS
    else:
        raise ValueError(f"unknown tau-bench domain: {domain}")
    return {t.get_info()["function"]["name"]: t.get_info()["function"]
            for t in ALL_TOOLS}


_JSON_TYPES = {
    "string": str, "integer": int, "number": (int, float), "boolean": bool,
    "array": list, "object": dict,
}


def _parse_args(args_raw) -> dict | None:
    """tau-bench stores arguments as a JSON string (gpt-4o runs) or as an
    already-parsed dict (sonnet runs) — accept both."""
    if isinstance(args_raw, dict):
        return args_raw
    try:
        args = json.loads(args_raw)
    except (json.JSONDecodeError, TypeError):
        return None
    return args if isinstance(args, dict) else None


def check_args_schema(args_raw, schema: dict | None) -> bool:
    """Parses + required present + no unknown params + types match."""
    args = _parse_args(args_raw)
    if args is None:
        return False
    if schema is None:                       # unknown tool name
        return False
    params = schema.get("parameters", {})
    props: dict[str, Any] = params.get("properties", {})
    required = params.get("required", [])
    if any(r not in args for r in required):
        return False
    for k, v in args.items():
        if k not in props:
            return False
        expect = _JSON_TYPES.get(props[k].get("type"))
        if expect and not isinstance(v, expect):
            # ints are acceptable where numbers are expected, but bool is
            # a subtype of int in python — reject bool-for-number
            if isinstance(v, bool) and expect is not bool:
                return False
            if not isinstance(v, expect):
                return False
    return True


def _normalize(v: Any) -> Any:
    if isinstance(v, dict):
        return {k: _normalize(x) for k, x in sorted(v.items())}
    if isinstance(v, list):
        return [_normalize(x) for x in v]
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return float(v)
    return v


def matches_gt_action(name: str, args_raw, gt_actions: list[dict]) -> bool:
    kwargs = _parse_args(args_raw)
    if kwargs is None:
        return False
    target = _normalize(kwargs)
    return any(a.get("name") == name and _normalize(a.get("kwargs", {})) == target
               for a in gt_actions)


# ---------------------------------------------------------------------------
# conversion
# ---------------------------------------------------------------------------

def task_type_of(domain: str, gt_actions: list[dict]) -> str:
    """<domain>_<first write-action family>, e.g. retail_exchange."""
    for a in gt_actions:
        kind = tool_kind(a.get("name", ""))
        if kind == "write":
            return f"{domain}_{a['name'].split('_')[0]}"
    return f"{domain}_info_only"


def convert_entry(entry: dict, domain: str, agent_id: str,
                  tool_schemas: dict[str, dict]) -> Trajectory | None:
    """One result entry -> one Trajectory (None if it has no tool calls)."""
    gt_actions = entry["info"]["task"].get("actions", [])
    messages = entry["traj"]
    total_chars = sum(len(str(m.get("content") or "")) for m in messages)

    # index tool results by tool_call_id
    results: dict[str, str] = {
        m.get("tool_call_id"): str(m.get("content") or "")
        for m in messages if m.get("role") == "tool"}

    steps: list[Step] = []
    chars_seen = 0
    prev_failed = False
    prev_tool: str | None = None
    n_fail = 0
    for m in messages:
        chars_seen += len(str(m.get("content") or ""))
        if m.get("role") != "assistant" or not m.get("tool_calls"):
            continue
        for tc in m["tool_calls"]:
            fn = tc.get("function", {})
            name = fn.get("name", "")
            args_raw = fn.get("arguments", "")
            parsed = _parse_args(args_raw)
            args_text = (json.dumps(parsed, sort_keys=True, ensure_ascii=False)
                         if parsed is not None else str(args_raw))
            reply = results.get(tc.get("id"), "")

            signals: dict[str, bool] = {
                "args_schema_valid": check_args_schema(
                    args_raw, tool_schemas.get(name)),
            }
            if name != "think":              # think has no env response
                signals["response_field_hit"] = not reply.startswith("Error:")
            if tool_kind(name) == "write":
                signals["args_semantics_correct"] = matches_gt_action(
                    name, args_raw, gt_actions)

            retry = prev_failed and prev_tool == name
            y = derive_step_outcome(signals)
            steps.append(Step(
                index=len(steps),
                action_type="tool_call",
                text=f"[{domain}] {name}({args_text})",
                q_skills=skills_for(name, retry),
                y=y,
                signals=signals,
                judge_source="program",
                z={"context_len_frac": min(1.0, chars_seen / max(1, total_chars)),
                   "prior_fail_frac": n_fail / max(1, len(steps))},
                prev_failed=prev_failed,
                tool_name=name,
            ))
            prev_failed = y == 0.0
            prev_tool = name
            n_fail += int(y == 0.0)

    if not steps:
        return None
    return Trajectory(
        traj_id=f"{agent_id}__{domain}#{entry['task_id']:04d}@{entry.get('trial', 0)}",
        agent_id=agent_id,
        task_id=f"{domain}#{entry['task_id']:04d}",
        task_type=task_type_of(domain, gt_actions),
        steps=steps,
        success=bool(entry.get("reward", 0.0) >= 1.0),
        tool_calls_used=len(steps),
        meta={"source": "tau-bench-historical", "trial": entry.get("trial", 0)},
    )


def convert_file(path: str | Path, domain: str, agent_id: str,
                 repo: str = TAUBENCH_REPO_DEFAULT) -> list[Trajectory]:
    schemas = load_tool_schemas(domain, repo)
    entries = json.loads(Path(path).read_text())
    out = []
    for e in entries:
        t = convert_entry(e, domain, agent_id, schemas)
        if t is not None:
            out.append(t)
    return out


def make_agent_spec(agent_id: str, backbone: str) -> AgentSpec:
    """AgentSpec for a real tau-bench agent (tool-calling, no scaffolds)."""
    return AgentSpec(agent_id=agent_id, backbone=backbone, planner="none",
                     reflection="none", toolset="full", memory="none",
                     is_api=True)
