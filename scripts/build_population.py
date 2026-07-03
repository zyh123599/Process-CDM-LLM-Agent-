#!/usr/bin/env python3
"""Build the M1 agent population manifest (and the 10-agent pilot subset).

Usage:
    python scripts/build_population.py [--config configs/population.yaml]
                                       [--out data/population]
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from process_cdm.population import build_population, select_pilot_subset
from process_cdm.schemas import BudgetSpec, save_agent_specs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/population.yaml")
    ap.add_argument("--out", default="data/population")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    specs = build_population(
        backbones=cfg["backbones"],
        planners=cfg["planners"],
        reflections=cfg["reflections"],
        toolsets=cfg["toolsets"],
        memories=cfg["memories"],
        budget=BudgetSpec(**cfg["budget"]),
        max_api_variants=cfg.get("max_api_variants"),
    )
    pilot = select_pilot_subset(specs, n=cfg["pilot"]["n_agents"],
                                seed=cfg["pilot"]["seed"])

    out = Path(args.out)
    save_agent_specs(specs, out / "agents.jsonl")
    save_agent_specs(pilot, out / "pilot_agents.jsonl")

    print(f"population: {len(specs)} variants -> {out/'agents.jsonl'}")
    for dim in ["backbone", "planner", "reflection", "toolset", "memory"]:
        counts = Counter(getattr(s, dim) for s in specs)
        print(f"  {dim:10s} {dict(counts)}")
    print(f"pilot subset ({len(pilot)}): {[s.agent_id for s in pilot]}")


if __name__ == "__main__":
    main()
