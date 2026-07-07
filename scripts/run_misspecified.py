#!/usr/bin/env python3
"""P1-1 runner: V1 advantage under correct vs misspecified generators.

Produces the "设定正确 vs 错误" table the execution doc asks for: how much
of the Process-CDM advantage survives when the data lack the assumed
structure (no_structure) or come from a baseline's own model class
(flat_logistic).

Usage:
    python scripts/run_misspecified.py --preset pilot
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
from process_cdm.diagnosis.evaluate import run_v1
from process_cdm.diagnosis.model import ModelConfig
from process_cdm.population import build_population, select_pilot_subset
from process_cdm.simulation.synthetic import WorldConfig
from process_cdm.simulation.synthetic_misspecified import MISSPECIFIED_WORLDS

PRESETS = {
    "pilot": dict(n_agents=10, tasks_per_type=8, svi_steps=3000),
    "full": dict(n_agents=None, tasks_per_type=8, svi_steps=5000),
    "smoke": dict(n_agents=6, tasks_per_type=3, svi_steps=600),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=list(PRESETS), default="pilot")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    preset = PRESETS[args.preset]

    grid = build_population()
    agents = (select_pilot_subset(grid, n=preset["n_agents"], seed=args.seed)
              if preset["n_agents"] else grid)
    cfg = ModelConfig(svi_steps=preset["svi_steps"], seed=args.seed)

    rows, details = [], {}
    for wname, wcls in MISSPECIFIED_WORLDS.items():
        t0 = time.time()
        world = wcls(agents, WorldConfig(
            tasks_per_type=preset["tasks_per_type"], seed=args.seed))
        arrays = build_arrays(world.generate(), agents)
        theta_true = (world.ground_truth()["theta_true"]
                      if wname != "flat_logistic" else None)
        res = run_v1(arrays, cfg, theta_true=theta_true, seed=args.seed)

        cdm = res.metrics_by_method["process_cdm"]["auc"]
        best_auc, best_name = max(
            (m["auc"], k) for k, m in res.metrics_by_method.items()
            if k != "process_cdm" and not np.isnan(m["auc"]))
        rec = res.extra.get("theta_recovery", {})
        rows.append({
            "world": wname, "cdm_auc": cdm, "best_baseline": best_name,
            "best_auc": best_auc, "gap": cdm - best_auc,
            "theta_mean_r": rec.get("mean_r"),
            "success_rate": float(arrays.y.mean()), "n_steps": arrays.n_obs,
        })
        details[wname] = res.to_dict()
        print(f"[{wname}] cdm={cdm:.4f} best={best_name} {best_auc:.4f} "
              f"gap={cdm-best_auc:+.4f} ({time.time()-t0:.0f}s)")

    out_dir = Path(args.out or f"results/misspecified_{args.preset}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(
        {"preset": args.preset, "seed": args.seed, "rows": rows,
         "details": details}, indent=2, default=float))

    correct_gap = next(r["gap"] for r in rows if r["world"] == "correct")
    table = ["| world | CDM AUC | best baseline | gap | gap retained | θ mean r |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        kept = (r["gap"] / correct_gap * 100) if correct_gap else float("nan")
        tr = f"{r['theta_mean_r']:.3f}" if r["theta_mean_r"] is not None else "n/a"
        table.append(
            f"| {r['world']} | {r['cdm_auc']:.4f} | {r['best_baseline']} "
            f"{r['best_auc']:.4f} | {r['gap']:+.4f} | {kept:.0f}% | {tr} |")

    (out_dir / "report.md").write_text(f"""# P1-1 misspecification — preset `{args.preset}`

V1 held-out step AUC when the generator matches the model's structural
assumptions (`correct`) vs when it does not. `no_structure`: no cascade,
no testlet, iid abilities (assumed structure absent). `flat_logistic`:
outcomes from ContextualLogistic's own model class (baseline correctly
specified, CDM misspecified; theta recovery is undefined there).

{chr(10).join(table)}

Reading: the fraction of the advantage retained under `no_structure` is
the part NOT attributable to fitting our own generating process; a
graceful (rather than inverted) result under `flat_logistic` bounds the
cost of the CDM's structural assumptions when they are wrong.
""")
    print(f"[done] -> {out_dir}/report.md")


if __name__ == "__main__":
    main()
