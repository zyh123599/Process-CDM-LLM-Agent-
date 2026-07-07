#!/usr/bin/env python3
"""End-to-end synthetic pilot: the month-1 engineering gate.

Pipeline: M1 population -> synthetic world (known ground truth) ->
M4 fit -> V1/V2/V3 vs baselines -> theta recovery -> markdown/JSON report.

This validates the inference machinery and the experiment pipeline BEFORE
real trajectory collection; results are about the machinery, not about real
agents (the report says so).

Usage:
    python scripts/run_pilot.py --preset pilot        # 10 agents, fast
    python scripts/run_pilot.py --preset full         # 80 agents
    python scripts/run_pilot.py --preset pilot --ablation no_testlet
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
from process_cdm.diagnosis.evaluate import run_v1, run_v2, run_v3
from process_cdm.diagnosis.model import ModelConfig
from process_cdm.population import build_population, select_pilot_subset
from process_cdm.simulation.synthetic import (
    HELDOUT_TASK_TYPES, SyntheticWorld, WorldConfig,
)

ABLATIONS = {
    "none": {},
    "no_testlet": {"use_testlet": False},
    "no_cascade": {"use_cascade": False},
    "no_embedding": {"use_embedding_items": False},
    "no_env": {"use_env_covariates": False},
    "no_covariates": {"use_agent_covariates": False},
    "no_hierarchy": {"use_hierarchy": False, "use_agent_covariates": False},
    "no_slip_guess": {"use_slip_guess": False},
}

PRESETS = {
    "pilot": dict(n_agents=10, tasks_per_type=8, svi_steps=3000),
    "full": dict(n_agents=None, tasks_per_type=8, svi_steps=5000),  # None = whole grid
    "smoke": dict(n_agents=6, tasks_per_type=3, svi_steps=600),
}


def fmt_table(results: list, metric_keys=("auc", "brier", "ece", "logloss")) -> str:
    lines = []
    for r in results:
        first = next(iter(r.metrics_by_method.values()))
        lines.append(f"\n#### {r.name}  (n_test = {first['n']})\n")
        lines.append("| method | " + " | ".join(metric_keys) + " |")
        lines.append("|" + "---|" * (len(metric_keys) + 1))
        aucs = [m["auc"] for m in r.metrics_by_method.values() if not np.isnan(m["auc"])]
        best_auc = max(aucs) if aucs else float("nan")
        for name, m in r.metrics_by_method.items():
            cells = []
            for k in metric_keys:
                val = m[k]
                if k == "auc" and not np.isnan(val) and abs(val - best_auc) < 1e-9:
                    cells.append(f"**{val:.4f}**")
                else:
                    cells.append(f"{val:.4f}")
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=list(PRESETS), default="pilot")
    ap.add_argument("--ablation", choices=list(ABLATIONS), default="none")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--llm-baseline", action="store_true",
                    help="append the LLM direct-prediction baseline "
                         "(needs an OpenAI-compatible API; replies cached)")
    args = ap.parse_args()
    preset = PRESETS[args.preset]

    t0 = time.time()
    # M1 population ---------------------------------------------------------
    grid = build_population()
    agents = (select_pilot_subset(grid, n=preset["n_agents"], seed=args.seed)
              if preset["n_agents"] else grid)

    # synthetic world -------------------------------------------------------
    world = SyntheticWorld(agents, WorldConfig(
        tasks_per_type=preset["tasks_per_type"], seed=args.seed))
    trajs = world.generate()
    gt = world.ground_truth()
    arrays = build_arrays(trajs, agents)
    n_steps = arrays.n_obs
    print(f"[gen] {len(agents)} agents x {len(trajs)//len(agents)} tasks "
          f"-> {len(trajs)} trajectories, {n_steps} steps "
          f"(overall success rate {arrays.y.mean():.3f})")

    cfg = ModelConfig(svi_steps=preset["svi_steps"], seed=args.seed,
                      ).ablate(**ABLATIONS[args.ablation])

    baselines = None
    if args.llm_baseline:
        from process_cdm.diagnosis.baselines import default_baselines
        from process_cdm.diagnosis.llm_baseline import LLMDirectPredictor
        baselines = default_baselines() + [LLMDirectPredictor()]

    # experiments -----------------------------------------------------------
    print("[V1] held-out step prediction ...")
    v1 = run_v1(arrays, cfg, theta_true=gt["theta_true"], seed=args.seed,
                baselines=baselines)
    print("[V2] cold-start (n_keep in 0/5/10/20) ...")
    v2 = run_v2(arrays, cfg, theta_true=gt["theta_true"], seed=args.seed,
                baselines=baselines)
    print("[V3] compositional transfer (held-out task types) ...")
    v3 = run_v3(arrays, cfg, HELDOUT_TASK_TYPES, theta_true=gt["theta_true"],
                baselines=baselines)

    all_results = [v1, *v2, v3]

    # report ----------------------------------------------------------------
    out_dir = Path(args.out or f"results/synthetic_{args.preset}"
                   + ("" if args.ablation == "none" else f"_abl-{args.ablation}"))
    out_dir.mkdir(parents=True, exist_ok=True)

    rec = v1.extra.get("theta_recovery", {})
    v2_rec_rows = []
    for r in v2:
        tr = r.extra.get("theta_recovery_new_agents", {})
        v2_rec_rows.append(
            f"| {r.extra['n_keep_trajs']} | {tr.get('mean_r', float('nan')):.3f} |")

    gap_note = []
    for r in all_results:
        cdm_auc = r.metrics_by_method["process_cdm"]["auc"]
        best_bl = max((m["auc"], k) for k, m in r.metrics_by_method.items()
                      if k != "process_cdm" and not np.isnan(m["auc"]))
        gap_note.append(f"| {r.name} | {cdm_auc:.4f} | {best_bl[1]} {best_bl[0]:.4f} "
                        f"| {cdm_auc - best_bl[0]:+.4f} |")

    wall = time.time() - t0
    report = f"""# Synthetic pilot report — preset `{args.preset}`, ablation `{args.ablation}`

**What this is**: parameter-recovery / pipeline validation on synthetic
trajectories with known ground truth (cascade, testlet, non-static item
difficulty and early termination all ON). It validates the M4 inference
machinery and the V1–V3 experiment pipeline **before** real trajectory
collection. It is *not* evidence about real agents.

- agents: {len(agents)} | trajectories: {len(trajs)} | steps: {n_steps}
- overall step success rate: {arrays.y.mean():.3f}
- model config: `{cfg}`
- wall time: {wall:.0f}s

## Headline: CDM vs strongest baseline (AUC)

| experiment | process_cdm | best baseline | gap |
|---|---|---|---|
{chr(10).join(gap_note)}

Pre-registered criterion: CDM ≥ best baseline on V1 with the gap **widening**
on V2 (cold start) and V3 (unseen task types).

## Ground-truth profile recovery (V1 fit)

- mean per-skill Pearson r(theta_true, theta_est): **{rec.get('mean_r', float('nan')):.3f}**
  (min over skills: {rec.get('min_r', float('nan')):.3f})

Cold-start recovery on new agents (V2 fits):

| trajectories kept per new agent | mean r on new agents |
|---|---|
{chr(10).join(v2_rec_rows)}

## Full metric tables
{fmt_table(all_results)}
"""
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(
        {"preset": args.preset, "ablation": args.ablation, "seed": args.seed,
         "n_agents": len(agents), "n_trajs": len(trajs), "n_steps": int(n_steps),
         "results": [r.to_dict() for r in all_results]},
        indent=2, default=float), encoding="utf-8")
    print(f"[done] wall={wall:.0f}s  report -> {out_dir/'report.md'}")


if __name__ == "__main__":
    main()
