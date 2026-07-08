#!/usr/bin/env python3
"""Aggregate results/*/metrics.json into seed-stability and V5 ablation tables.

Scans every ``results/<dir>/metrics.json`` produced by run_pilot.py, groups
runs by the ``(preset, ablation, seed)`` recorded inside each file, and
writes ``results/summary.md``:

  1. Seed stability — for ablation=none, CDM AUC and gap-vs-best-baseline
     mean ± std across seeds, per experiment and preset. Confirms the
     structural-generalization result is not a single-seed fluke.
  2. V5 ablation — for each preset, each ablation's delta in CDM AUC and
     theta-recovery vs the full (none) model at the same seed. Larger |Δ|
     = the removed component matters more (research plan V5).

Pure stdlib + numpy; runs in a second, no model refit, no GPU.

Usage:
    python scripts/aggregate_results.py [--results-dir results]
                                        [--out results/summary.md]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

# canonical experiment ordering for stable tables
EXPERIMENT_ORDER = [
    "V1_heldout_prediction",
    "V2_coldstart_n0", "V2_coldstart_n5", "V2_coldstart_n10", "V2_coldstart_n20",
    "V3_compositional_transfer",
]


def _theta_r(extra: dict) -> float | None:
    for key in ("theta_recovery", "theta_recovery_new_agents"):
        rec = extra.get(key)
        if rec and rec.get("mean_r") is not None:
            return float(rec["mean_r"])
    return None


def _summarize_run(run: dict) -> dict:
    """Per-experiment: CDM AUC, strongest baseline, gap, theta recovery."""
    rows = {}
    for r in run["results"]:
        methods = r["metrics"]
        cdm = methods["process_cdm"]["auc"]
        bls = [(m["auc"], k) for k, m in methods.items()
               if k != "process_cdm" and m.get("auc") is not None
               and not np.isnan(m["auc"])]
        best_auc, best_name = max(bls) if bls else (float("nan"), "none")
        rows[r["name"]] = dict(
            cdm_auc=cdm, best_bl=best_name, best_bl_auc=best_auc,
            gap=cdm - best_auc, theta_r=_theta_r(r.get("extra", {})))
    return rows


def load_runs(results_dir: str) -> list[dict]:
    runs = []
    for path in sorted(glob.glob(os.path.join(results_dir, "*", "metrics.json"))):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)          # json.load tolerates NaN tokens
        # skip non-sweep artifacts that also write metrics.json but lack the
        # synthetic-sweep schema (preset + results list), e.g. the real-data
        # tau-bench pilot (keyed by "dataset") or ad-hoc runs.
        if "preset" not in d or "results" not in d:
            continue
        d.setdefault("ablation", "none")
        d["_rows"] = _summarize_run(d)
        d["_path"] = path
        runs.append(d)
    return runs


def _experiments_in(runs: list[dict]) -> list[str]:
    seen = []
    for r in runs:
        for n in r["_rows"]:
            if n not in seen:
                seen.append(n)
    return [e for e in EXPERIMENT_ORDER if e in seen] + \
           [n for n in seen if n not in EXPERIMENT_ORDER]


def seed_stability_section(runs: list[dict]) -> str:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in runs:
        if r["ablation"] == "none":
            groups[r["preset"]].append(r)

    out = ["## 1. Seed stability (ablation = none)\n",
           "CDM AUC and gap vs the strongest baseline, aggregated over seeds. "
           "A gap that stays positive with small std across seeds is the "
           "structural-generalization result holding up.\n"]
    for preset, rs in sorted(groups.items()):
        seeds = sorted(x["seed"] for x in rs)
        out.append(f"\n### preset = `{preset}`  (seeds {seeds}, n={len(rs)})\n")
        out.append("| experiment | CDM AUC (mean ± std) | gap vs best baseline (mean ± std) |")
        out.append("|---|---|---|")
        for e in _experiments_in(rs):
            aucs = np.array([x["_rows"][e]["cdm_auc"] for x in rs if e in x["_rows"]])
            gaps = np.array([x["_rows"][e]["gap"] for x in rs if e in x["_rows"]])
            out.append(f"| {e} | {aucs.mean():.4f} ± {aucs.std():.4f} "
                       f"| {gaps.mean():+.4f} ± {gaps.std():.4f} |")
    return "\n".join(out)


def ablation_section(runs: list[dict]) -> tuple[str, list[str]]:
    idx = {(r["preset"], r["ablation"], r["seed"]): r for r in runs}
    presets = sorted({r["preset"] for r in runs})
    out = ["\n## 2. V5 ablation — Δ vs full model (same preset & seed)\n",
           "Each cell is `ablated − full` CDM AUC (and V1 θ-recovery). "
           "**Negative = removing that component hurts**; larger |Δ| = more "
           "critical. Columns are the six V1/V2/V3 experiments.\n"]
    headlines: list[str] = []
    for preset in presets:
        abls = sorted({r["ablation"] for r in runs
                       if r["preset"] == preset and r["ablation"] != "none"})
        if not abls:
            continue
        none_seeds = sorted({r["seed"] for r in runs
                             if r["preset"] == preset and r["ablation"] == "none"})
        if not none_seeds:
            continue
        seed = none_seeds[0]
        base = idx.get((preset, "none", seed))
        if base is None:
            continue
        exps = _experiments_in([base])
        out.append(f"\n### preset = `{preset}`  (baseline: full model, seed {seed})\n")
        out.append("| ablation | " + " | ".join(e.replace("_", " ") for e in exps)
                   + " | V1 Δθr |")
        out.append("|" + "---|" * (len(exps) + 2))
        worst = None  # (delta_auc_v1, ablation)
        for abl in abls:
            run = idx.get((preset, abl, seed))
            if run is None:
                continue
            cells = []
            for e in exps:
                if e in run["_rows"] and e in base["_rows"]:
                    d = run["_rows"][e]["cdm_auc"] - base["_rows"][e]["cdm_auc"]
                    cells.append(f"{d:+.4f}")
                else:
                    cells.append("n/a")
            v1 = "V1_heldout_prediction"
            dtr = "n/a"
            if v1 in run["_rows"] and v1 in base["_rows"]:
                a, b = run["_rows"][v1]["theta_r"], base["_rows"][v1]["theta_r"]
                if a is not None and b is not None:
                    dtr = f"{a - b:+.3f}"
                    dv1 = run["_rows"][v1]["cdm_auc"] - base["_rows"][v1]["cdm_auc"]
                    if worst is None or dv1 < worst[0]:
                        worst = (dv1, abl)
            out.append(f"| {abl} | " + " | ".join(cells) + f" | {dtr} |")
        if worst is not None:
            headlines.append(
                f"- `{preset}`: most critical component (largest V1 AUC drop) "
                f"is **{worst[1]}** (ΔAUC {worst[0]:+.4f}).")
    return "\n".join(out), headlines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    runs = load_runs(args.results_dir)
    if not runs:
        raise SystemExit(f"no metrics.json under {args.results_dir}/*/")

    inventory = defaultdict(list)
    for r in runs:
        inventory[(r["preset"], r["ablation"])].append(r["seed"])

    seed_sec = seed_stability_section(runs)
    abl_sec, headlines = ablation_section(runs)

    inv_lines = ["## 0. Runs discovered\n",
                 f"{len(runs)} runs under `{args.results_dir}/`.\n",
                 "| preset | ablation | seeds |", "|---|---|---|"]
    for (preset, abl), seeds in sorted(inventory.items()):
        inv_lines.append(f"| {preset} | {abl} | {sorted(seeds)} |")

    head = ["# Aggregated results summary\n",
            "Generated by `scripts/aggregate_results.py` from committed "
            "`results/*/metrics.json` (synthetic validation; see individual "
            "`report.md` files and the caveat therein).\n"]
    if headlines:
        head.append("**Ablation headline:**")
        head.extend(headlines)
        head.append("")

    report = "\n".join(head) + "\n" + "\n".join(inv_lines) + "\n\n" + \
        seed_sec + "\n" + abl_sec + "\n"

    out = args.out or os.path.join(args.results_dir, "summary.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"[aggregate] {len(runs)} runs -> {out}")
    for h in headlines:
        print(h)


if __name__ == "__main__":
    main()
