#!/usr/bin/env python3
"""P1-2 label audit: stratified step sample for human κ verification.

Generate (default): a markdown audit sheet with trajectory context per
sampled step, program label at the very end (annotate blind, then compare).

    python scripts/audit_taubench_labels.py --n 50 --seed 1

Score: after filling the "human y" column in the generated CSV, compute
Cohen's kappa:

    python scripts/audit_taubench_labels.py --score results/taubench_audit_sample.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from process_cdm.scenarios.taubench import TAUBENCH_REPO_DEFAULT, convert_file

SOURCES = [
    ("gpt-4o-retail.json", "retail", "gpt-4o"),
    ("gpt-4o-airline.json", "airline", "gpt-4o"),
    ("sonnet-35-new-retail.json", "retail", "sonnet-35"),
    ("sonnet-35-new-airline.json", "airline", "sonnet-35"),
]


def generate(args) -> None:
    rng = np.random.default_rng(args.seed)
    pool = []  # (traj, step_idx)
    for fname, domain, agent_id in SOURCES:
        for t in convert_file(Path(args.repo) / "historical_trajectories" / fname,
                              domain, agent_id, args.repo):
            for s in t.steps:
                is_write = "state_tracking" in s.q_skills
                pool.append((t, s, is_write))

    # stratify: y {0,1} x {read, write}, equal shares
    strata = {}
    for t, s, w in pool:
        strata.setdefault((int(s.y), w), []).append((t, s))
    per = max(1, args.n // len(strata))
    picked = []
    for key, items in sorted(strata.items()):
        take = min(per, len(items))
        idx = rng.choice(len(items), size=take, replace=False)
        picked.extend(items[i] for i in idx)
    rng.shuffle(picked)

    md, rows = [], []
    for i, (t, s) in enumerate(picked):
        ctx = "\n".join(
            f"  {p.index}. {p.tool_name} -> "
            f"{'ok' if p.y else 'FAIL'}" for p in t.steps[:s.index][-5:])
        md.append(f"""## #{i}  ({t.traj_id}, step {s.index})

- task type: `{t.task_type}` | trajectory success: {t.success}
- previous steps:\n{ctx or '  (first step)'}
- **this step**: `{s.text[:400]}`
- signals: `{json.dumps(s.signals)}`

**human y (0/1):** ____
""")
        rows.append({"i": i, "traj_id": t.traj_id, "step": s.index,
                     "program_y": int(s.y), "human_y": ""})

    out_md = Path("results/taubench_audit_sample.md")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    # program labels at the very end so annotation can stay blind
    tail = "\n".join(f"- #{r['i']}: program_y = {r['program_y']}" for r in rows)
    out_md.write_text("# τ-bench step-label audit sheet\n\n"
                      "Annotate **human y** for every item BEFORE reading the "
                      "program labels at the bottom.\n\n"
                      + "\n".join(md)
                      + "\n\n---\n\n## Program labels (do not read first)\n\n"
                      + tail)
    out_csv = Path("results/taubench_audit_sample.csv")
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["i", "traj_id", "step",
                                          "program_y", "human_y"])
        w.writeheader()
        w.writerows(rows)
    print(f"[done] {len(rows)} steps -> {out_md} + {out_csv}")


def score(path: str) -> None:
    with open(path) as f:
        rows = [r for r in csv.DictReader(f) if r["human_y"].strip() != ""]
    if not rows:
        raise SystemExit("no human_y filled in yet")
    a = np.array([int(r["program_y"]) for r in rows])
    b = np.array([int(r["human_y"]) for r in rows])
    po = float((a == b).mean())
    pe = float((a == 1).mean() * (b == 1).mean()
               + (a == 0).mean() * (b == 0).mean())
    kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    print(f"n={len(rows)}  agreement={po:.3f}  kappa={kappa:.3f} "
          f"(kill line: >= 0.6)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=TAUBENCH_REPO_DEFAULT)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--score", default=None,
                    help="CSV with human_y filled; print Cohen's kappa")
    args = ap.parse_args()
    if args.score:
        score(args.score)
    else:
        generate(args)


if __name__ == "__main__":
    main()
