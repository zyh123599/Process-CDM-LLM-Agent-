#!/usr/bin/env python3
"""P0-3 DoD: sample-efficiency curve — data volume vs held-out AUC.

Fixes one V1 step-holdout split, then refits Process-CDM and the strongest
baselines on nested random fractions of the training rows and evaluates on
the SAME test rows. The acceptance story this feeds: if the neural
baseline matches the CDM at 100% data, how many times more data does it
need to reach the CDM's low-data AUC ("神经基线需 N× 数据才追平").

Usage:
    python scripts/sample_efficiency.py --preset pilot
    python scripts/sample_efficiency.py --preset full --fracs 0.05 0.1 0.2 0.4 0.7 1.0
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from process_cdm.diagnosis.baselines import ContextualLogistic, EmbeddingMatch
from process_cdm.diagnosis.dataset import build_arrays
from process_cdm.diagnosis.evaluate import compute_metrics, split_v1
from process_cdm.diagnosis.model import DiagnosisModel, ModelConfig
from process_cdm.diagnosis.neural import GRUSequenceBaseline
from process_cdm.population import build_population, select_pilot_subset
from process_cdm.simulation.synthetic import SyntheticWorld, WorldConfig

PRESETS = {
    "pilot": dict(n_agents=10, tasks_per_type=8, svi_steps=3000),
    "full": dict(n_agents=None, tasks_per_type=8, svi_steps=5000),
    "smoke": dict(n_agents=6, tasks_per_type=3, svi_steps=600),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=list(PRESETS), default="pilot")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fracs", type=float, nargs="+",
                    default=[0.05, 0.1, 0.2, 0.4, 0.7, 1.0])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    preset = PRESETS[args.preset]

    grid = build_population()
    agents = (select_pilot_subset(grid, n=preset["n_agents"], seed=args.seed)
              if preset["n_agents"] else grid)
    world = SyntheticWorld(agents, WorldConfig(
        tasks_per_type=preset["tasks_per_type"], seed=args.seed))
    arrays = build_arrays(world.generate(), agents)
    train_idx, test_idx = split_v1(arrays, 0.2, "step", args.seed)
    y_test = arrays.y[test_idx]
    print(f"[gen] {arrays.n_obs} steps, train {len(train_idx)}, test {len(test_idx)}")

    cfg = ModelConfig(svi_steps=preset["svi_steps"], seed=args.seed)
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(train_idx))  # nested subsets

    def methods():
        return {
            "process_cdm": lambda tr: DiagnosisModel(cfg).fit(arrays, tr)
                .predict_proba(arrays, test_idx),
            "gru_sequence": lambda tr: GRUSequenceBaseline(seed=args.seed)
                .fit(arrays, tr).predict_proba(arrays, test_idx),
            "contextual_logistic": lambda tr: ContextualLogistic()
                .fit(arrays, tr).predict_proba(arrays, test_idx),
            "embedding_match": lambda tr: EmbeddingMatch()
                .fit(arrays, tr).predict_proba(arrays, test_idx),
        }

    rows = []
    for frac in args.fracs:
        n = max(50, int(round(frac * len(train_idx))))
        tr = train_idx[np.sort(perm[:n])]
        for name, fn in methods().items():
            t0 = time.time()
            auc = compute_metrics(y_test, fn(tr))["auc"]
            rows.append({"frac": frac, "n_train": int(n), "method": name,
                         "auc": auc})
            print(f"  frac={frac:<5} {name:<20} auc={auc:.4f} "
                  f"({time.time()-t0:.0f}s)")

    out_dir = Path(args.out or f"results/sample_efficiency_{args.preset}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "curve.json").write_text(json.dumps(
        {"preset": args.preset, "seed": args.seed, "rows": rows}, indent=2))

    # markdown table
    fracs = sorted({r["frac"] for r in rows})
    names = list(methods())
    lines = ["| n_train | " + " | ".join(names) + " |",
             "|" + "---|" * (len(names) + 1)]
    for f in fracs:
        n = next(r["n_train"] for r in rows if r["frac"] == f)
        cells = [f"{next(r['auc'] for r in rows if r['frac'] == f and r['method'] == m):.4f}"
                 for m in names]
        lines.append(f"| {n} | " + " | ".join(cells) + " |")
    (out_dir / "curve.md").write_text(
        f"# Sample efficiency — preset `{args.preset}` (V1 holdout, AUC)\n\n"
        + "\n".join(lines) + "\n")

    # plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    for m in names:
        xs = [r["n_train"] for r in rows if r["method"] == m]
        ys = [r["auc"] for r in rows if r["method"] == m]
        ax.plot(xs, ys, marker="o", label=m)
    ax.set_xscale("log")
    ax.set_xlabel("training steps")
    ax.set_ylabel("held-out AUC (V1)")
    ax.set_title(f"Sample efficiency ({args.preset})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "curve.png", dpi=150)
    print(f"[done] -> {out_dir}/curve.{{json,md,png}}")


if __name__ == "__main__":
    main()
