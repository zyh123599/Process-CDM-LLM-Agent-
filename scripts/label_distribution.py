#!/usr/bin/env python3
"""§2 label distribution report (runs BEFORE any model evaluation).

Prints L0/L1/L2 positive rates overall, per agent, per task type, so the
one-time L1 balance calibration (if the L1 rate falls outside [0.25,0.75])
is decided on label distribution alone — never on model behaviour.
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from process_cdm.scenarios.taubench import TAUBENCH_REPO_DEFAULT, load_tool_schemas
from process_cdm.scenarios.taubench_labels import label_entry
import json

SOURCES = [
    ("gpt-4o-retail.json", "retail", "gpt-4o"),
    ("gpt-4o-airline.json", "airline", "gpt-4o"),
    ("sonnet-35-new-retail.json", "retail", "sonnet-35"),
    ("sonnet-35-new-airline.json", "airline", "sonnet-35"),
]


def main() -> None:
    repo = sys.argv[1] if len(sys.argv) > 1 else TAUBENCH_REPO_DEFAULT
    rows = []  # (agent, domain, task_type_hint, L0, L1, L2)
    for fname, domain, agent in SOURCES:
        schemas = load_tool_schemas(domain, repo)
        entries = json.loads((Path(repo) / "historical_trajectories" / fname).read_text())
        for e in entries:
            for lab in label_entry(e, schemas):
                rows.append((agent, domain, lab["L0"], lab["L1"], lab["L2"]))
    rows = np.array([(r[2], r[3], r[4]) for r in rows], dtype=float)
    tags = [(r[0], r[1]) for r in
            ((a, d, l0, l1, l2) for a, d, l0, l1, l2 in
             [(x[0], x[1], 0, 0, 0) for x in []])]  # placeholder, unused

    L0, L1, L2 = rows[:, 0], rows[:, 1], rows[:, 2]
    print(f"total steps: {len(rows)}")
    print(f"L0 (v1, no-error)   positive rate: {L0.mean():.4f}")
    print(f"L1 (strict binary)  positive rate: {L1.mean():.4f}"
          f"   {'IN' if 0.25 <= L1.mean() <= 0.75 else 'OUT OF'} [0.25,0.75]")
    print("L2 (4-level) distribution:",
          {g: round(float((L2 == g).mean()), 4) for g in (0, 1, 2, 3)})

    # per agent x domain breakdown
    by = defaultdict(lambda: [0, 0.0, 0.0])
    i = 0
    for fname, domain, agent in SOURCES:
        schemas = load_tool_schemas(repo=repo, domain=domain)
        entries = json.loads((Path(repo) / "historical_trajectories" / fname).read_text())
        for e in entries:
            for lab in label_entry(e, schemas):
                k = (agent, domain)
                by[k][0] += 1
                by[k][1] += lab["L1"]
                by[k][2] += lab["L0"]
    print("\nper agent x domain (n, L1 rate, L0 rate):")
    for k, (n, s1, s0) in sorted(by.items()):
        print(f"  {k[0]:<10} {k[1]:<8} n={n:<6} L1={s1/n:.3f}  L0={s0/n:.3f}")


if __name__ == "__main__":
    main()
