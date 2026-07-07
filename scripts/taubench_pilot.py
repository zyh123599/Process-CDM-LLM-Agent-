#!/usr/bin/env python3
"""P1-2 end-to-end: tau-bench historical trajectories -> M4 inference.

Chain: historical JSON -> Step schema (operationalized labels) -> JSONL
corpus -> step-text embeddings (P1-3 pipeline) -> ModelArrays -> M4 fit ->
V1/V3 vs baselines + theta profiles + identifiability report.

This is REAL data (2 agents: gpt-4o, sonnet-35-new; retail + airline), so
it is the first read on H1 — whether step-level process signal exists at
all. With only 2 agents the ability hierarchy is degenerate (V2 cold-start
is skipped; agent-covariate pooling has nothing to pool), so kill-line
numbers here are indicative, not the §3 verdict — that needs the 10-agent
pilot collection.

Usage:
    python scripts/taubench_pilot.py [--repo /path/to/tau-bench]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from process_cdm.diagnosis.dataset import build_arrays
from process_cdm.diagnosis.evaluate import run_v1, run_v3
from process_cdm.diagnosis.identifiability_report import identifiability_report
from process_cdm.diagnosis.model import ModelConfig
from process_cdm.embedding import EmbeddingPipeline
from process_cdm.scenarios.taubench import (
    TAUBENCH_REPO_DEFAULT, convert_file, make_agent_spec)
from process_cdm.schemas import save_trajectories

SOURCES = [  # (file, domain, agent_id, backbone)
    ("gpt-4o-retail.json", "retail", "gpt-4o", "gpt-4o"),
    ("gpt-4o-airline.json", "airline", "gpt-4o", "gpt-4o"),
    ("sonnet-35-new-retail.json", "retail", "sonnet-35", "sonnet-35-new"),
    ("sonnet-35-new-airline.json", "airline", "sonnet-35", "sonnet-35-new"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=TAUBENCH_REPO_DEFAULT)
    ap.add_argument("--svi-steps", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/taubench_pilot")
    args = ap.parse_args()
    t0 = time.time()

    # 1. convert ------------------------------------------------------------
    trajs, agents = [], {}
    for fname, domain, agent_id, backbone in SOURCES:
        path = Path(args.repo) / "historical_trajectories" / fname
        ts = convert_file(path, domain, agent_id, args.repo)
        trajs.extend(ts)
        agents[agent_id] = make_agent_spec(agent_id, backbone)
        print(f"[convert] {fname}: {len(ts)} trajs, "
              f"{sum(len(t) for t in ts)} steps")
    agents = list(agents.values())
    data_dir = Path("data/taubench")
    n = save_trajectories(trajs, data_dir / "historical.jsonl")
    print(f"[save] {n} trajectories -> {data_dir/'historical.jsonl'}")

    # 2. embed (P1-3 pipeline, cached) ---------------------------------------
    EmbeddingPipeline(cache_dir=data_dir / "emb_cache").embed_trajectories(trajs)

    # 3. arrays with the observed skill subset -------------------------------
    observed = sorted({sk for t in trajs for s in t.steps for sk in s.q_skills})
    arrays = build_arrays(trajs, agents, skill_keys=observed)
    print(f"[arrays] {arrays.n_obs} steps, {arrays.n_agents} agents, "
          f"K={arrays.n_skills} observed skills, "
          f"step success {arrays.y.mean():.3f}")

    # 4. experiments ----------------------------------------------------------
    cfg = ModelConfig(svi_steps=args.svi_steps, seed=args.seed)
    print("[V1] held-out steps ...")
    v1 = run_v1(arrays, cfg, seed=args.seed)
    # V3: hold out one task family per domain (unseen skill combinations)
    held = [tt for tt in arrays.task_types
            if tt.endswith("_exchange") or tt.endswith("_update")]
    print(f"[V3] held-out task types: {held}")
    v3 = run_v3(arrays, cfg, held)

    # 5. theta profiles from a full-data fit ---------------------------------
    from process_cdm.diagnosis.model import DiagnosisModel
    full = DiagnosisModel(cfg).fit(arrays, np.arange(arrays.n_obs))
    mean, sd = full.theta_summary()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "identifiability.md").write_text(identifiability_report(arrays))

    prof = ["| skill | " + " | ".join(
        f"{a.agent_id} θ (±sd)" for a in agents) + " |",
        "|" + "---|" * (len(agents) + 1)]
    for k, key in enumerate(arrays.skill_keys):
        cells = " | ".join(f"{mean[a, k]:+.2f} (±{sd[a, k]:.2f})"
                           for a in range(len(agents)))
        prof.append(f"| {key} | {cells} |")

    def gap_row(r):
        cdm = r.metrics_by_method["process_cdm"]["auc"]
        best = max((m["auc"], k) for k, m in r.metrics_by_method.items()
                   if k != "process_cdm" and not np.isnan(m["auc"]))
        return (f"| {r.name} | {cdm:.4f} | {best[1]} {best[0]:.4f} "
                f"| {cdm - best[0]:+.4f} |")

    report = f"""# tau-bench pilot — REAL trajectories (P1-2 end-to-end)

- source: tau-bench `historical_trajectories/` (gpt-4o, sonnet-35-new;
  retail + airline), converted by `process_cdm/scenarios/taubench.py`
- trajectories: {len(trajs)} | steps: {arrays.n_obs} | agents: {len(agents)}
- step success rate: {arrays.y.mean():.3f} | trajectory success rate: \
{np.mean([t.success for t in trajs]):.3f}
- observed skills (K={arrays.n_skills}): {', '.join(arrays.skill_keys)}
- embedding backend: tfidf-svd-v1 (placeholder; swap for a neural backend
  before paper runs)
- wall time: {time.time()-t0:.0f}s

**Scope caveat**: 2 agents make the ability hierarchy degenerate — V2
cold-start is skipped and these numbers preview but do not decide the §3
kill lines (that needs the 10-agent pilot collection).

## CDM vs strongest baseline (AUC)

| experiment | process_cdm | best baseline | gap |
|---|---|---|---|
{gap_row(v1)}
{gap_row(v3)}

## θ profiles (full-data fit)

{chr(10).join(prof)}

See `identifiability.md` for coverage/collinearity caveats on these
profiles (tool_selection and param_construction co-occur on every step
here, so only their sum is identified).

## Full metric tables

"""
    from run_pilot import fmt_table  # same directory
    report += fmt_table([v1, v3])
    (out / "report.md").write_text(report)
    (out / "metrics.json").write_text(json.dumps(
        {"dataset": "taubench_historical", "seed": args.seed,
         "n_trajs": len(trajs), "n_steps": int(arrays.n_obs),
         "results": [v1.to_dict(), v3.to_dict()]},
        indent=2, default=float))
    print(f"[done] wall={time.time()-t0:.0f}s -> {out/'report.md'}")


if __name__ == "__main__":
    main()
