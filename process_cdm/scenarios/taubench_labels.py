"""Death-certificate step labels v2 for τ-bench (pre-registered).

The v1 label (`taubench.py`) called a step successful whenever the tool
call executed without an "Error:" reply. On real data that yields an
0.887 positive rate — near-degenerate, all methods pinned at AUC 0.92+.
This module defines information-denser labels that depend ONLY on ground
truth already shipped with every τ-bench task:

    info.task.actions  — the ORACLE action sequence: the exact tool calls
                         (reads AND writes) a correct resolution performs,
                         with canonical kwargs.

No LLM judge, no model predictions, fully deterministic and reproducible.

## L1 — strict binary (primary verdict label)

A step is a success (y=1) iff ALL of:
  (a) no exception   — args schema-valid AND reply not "Error: ...";
  (b) advances toward the goal — its (tool_name, normalized kwargs)
      matches an oracle action that has NOT yet been consumed by an
      earlier step;
  (c) non-redundant  — enforced by (b): each oracle action is consumable
      once, so a second identical correct call finds nothing to consume
      and scores 0.

Set-consumption (any not-yet-consumed oracle action), not strict order:
agents legitimately reorder independent steps. `think`/`calculate` never
appear in oracle action lists, so they score 0 (they do not advance
environment state) — documented, not a bug.

## L2 — 4-level ordinal (sensitivity label)

  0  invalid/exception (schema-invalid OR "Error:" reply)
  1  executed but no state advance (redundant, exploratory, think, or an
     extra call matching no oracle action)
  2  partial advance — RIGHT tool (name matches an unconsumed oracle
     action) but wrong/incomplete kwargs
  3  complete correct step — (name, kwargs) matches an unconsumed oracle
     action

Consumption for L2 mirrors L1: a full match consumes the oracle action; a
name-only match does not (the agent may still get it right later).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..schemas import Step, Trajectory
from .base import derive_step_outcome
from .taubench import (READ_PREFIXES, WRITE_PREFIXES, _parse_args,
                       check_args_schema, load_tool_schemas, skills_for,
                       task_type_of, tool_kind)


def _normalize(v: Any) -> Any:
    if isinstance(v, dict):
        return tuple(sorted((k, _normalize(x)) for k, x in v.items()))
    if isinstance(v, (list, tuple)):
        return tuple(_normalize(x) for x in v)
    if isinstance(v, bool):
        return ("bool", v)
    if isinstance(v, (int, float)):
        return ("num", float(v))
    return ("str", str(v))


def _oracle_pool(entry: dict) -> list[tuple[str, Any]]:
    """(name, normalized-kwargs) for each oracle action, order preserved."""
    actions = entry.get("info", {}).get("task", {}).get("actions", []) or []
    return [(a.get("name", ""), _normalize(a.get("kwargs", {}))) for a in actions]


def label_entry(entry: dict, tool_schemas: dict[str, dict]) -> list[dict]:
    """Return per-tool-call-step dicts {L0, L1, L2} for one task entry."""
    oracle = _oracle_pool(entry)
    consumed = [False] * len(oracle)
    results = {m.get("tool_call_id"): str(m.get("content") or "")
               for m in entry["traj"] if m.get("role") == "tool"}

    out = []
    for m in entry["traj"]:
        if m.get("role") != "assistant" or not m.get("tool_calls"):
            continue
        for tc in m["tool_calls"]:
            fn = tc.get("function", {})
            name = fn.get("name", "")
            args_raw = fn.get("arguments", "")
            reply = results.get(tc.get("id"), "")

            schema_ok = check_args_schema(args_raw, tool_schemas.get(name))
            no_error = (name == "think") or (not reply.startswith("Error:"))
            no_exception = schema_ok and no_error
            # L0: the v1 label (executed without error) for the delta table
            l0 = 1.0 if no_error and schema_ok else 0.0

            key = (name, _normalize(_parse_args(args_raw) or {}))
            full_hit = name_hit = None
            for i, (on, ok) in enumerate(oracle):
                if consumed[i]:
                    continue
                if on == name and ok == key[1] and full_hit is None:
                    full_hit = i
                elif on == name and name_hit is None:
                    name_hit = i

            if not no_exception:
                l1, l2 = 0.0, 0
            elif full_hit is not None:
                consumed[full_hit] = True
                l1, l2 = 1.0, 3
            elif name_hit is not None:
                l1, l2 = 0.0, 2               # right tool, wrong kwargs
            else:
                l1, l2 = 0.0, 1               # executed, no oracle advance
            out.append({"L0": l0, "L1": l1, "L2": l2, "name": name,
                        "args_raw": args_raw, "reply": reply,
                        "schema_ok": schema_ok, "no_error": no_error})
    return out


def relabel_file(path, domain: str, agent_id: str, repo: str,
                 label: str = "L1") -> list[Trajectory]:
    """Convert a τ-bench history file into trajectories carrying the v2
    label as Step.y (L0/L1/L2 all stashed in Step.signals for audit)."""
    schemas = load_tool_schemas(domain, repo)
    entries = json.loads(Path(path).read_text())
    trajs = []
    for entry in entries:
        labs = label_entry(entry, schemas)
        if not labs:
            continue
        gt_actions = entry["info"]["task"].get("actions", [])
        total = sum(len(str(m.get("content") or "")) for m in entry["traj"])
        steps, seen, chars, prev_fail, prev_tool, nfail = [], 0, 0, False, None, 0
        li = 0
        for m in entry["traj"]:
            chars += len(str(m.get("content") or ""))
            if m.get("role") != "assistant" or not m.get("tool_calls"):
                continue
            for tc in m["tool_calls"]:
                lab = labs[li]; li += 1
                name = lab["name"]
                parsed = _parse_args(lab["args_raw"])
                args_text = (json.dumps(parsed, sort_keys=True, ensure_ascii=False)
                             if parsed is not None else str(lab["args_raw"]))
                y = {"L0": lab["L0"], "L1": lab["L1"],
                     "L2": lab["L2"] / 3.0}[label]
                retry = prev_fail and prev_tool == name
                steps.append(Step(
                    index=len(steps), action_type="tool_call",
                    text=f"[{domain}] {name}({args_text})",
                    q_skills=skills_for(name, retry), y=float(y),
                    signals={"L0": bool(lab["L0"]), "L1": bool(lab["L1"]),
                             "L2": lab["L2"], "schema_ok": lab["schema_ok"],
                             "no_error": lab["no_error"]},
                    judge_source="program",
                    z={"context_len_frac": min(1.0, chars / max(1, total)),
                       "prior_fail_frac": nfail / max(1, len(steps))},
                    prev_failed=prev_fail, tool_name=name))
                prev_fail = steps[-1].y == 0.0
                prev_tool = name
                nfail += int(steps[-1].y == 0.0)
        if steps:
            trajs.append(Trajectory(
                traj_id=f"{agent_id}__{domain}#{entry['task_id']:04d}@{entry.get('trial', 0)}",
                agent_id=agent_id, task_id=f"{domain}#{entry['task_id']:04d}",
                task_type=task_type_of(domain, gt_actions), steps=steps,
                success=bool(entry.get("reward", 0.0) >= 1.0),
                tool_calls_used=len(steps),
                meta={"source": "tau-bench-historical", "label": label}))
    return trajs
