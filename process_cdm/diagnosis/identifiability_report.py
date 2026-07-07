"""P1-4: theta identifiability diagnostics for a step-observation corpus.

Synthetic recovery already shows weak skills (mean r 0.699, min 0.568
under a CORRECTLY specified model), and real data will be worse. With
K=10 skills over ~80 agents, identifiability dies two ways:

1. coverage — a skill with few observations (or observed for few agents)
   has too little likelihood to move off its prior;
2. collinearity — skills that (almost) always co-occur in q-vectors are
   only identified up to their sum (the model can trade one off against
   the other freely).

This module quantifies both from ``ModelArrays`` alone (no fit needed)
and emits merge/coverage recommendations. Any taxonomy change it triggers
must re-run the §3 kill-line experiments (execution doc v2, P1-4).

Usage:
    python -m process_cdm.diagnosis.identifiability_report --preset pilot
"""

from __future__ import annotations

import numpy as np

from .dataset import ModelArrays

CORR_FLAG = 0.85       # |column correlation| above this -> merge candidate
MIN_OBS_FRAC = 0.03    # skill seen in < 3% of steps -> coverage flag
MIN_ALONE_FRAC = 0.05  # skill (almost) never the sole requirement -> flag


def q_column_correlation(q: np.ndarray) -> np.ndarray:
    """Pearson correlation between Q-matrix columns over observed steps."""
    qc = q - q.mean(axis=0)
    sd = qc.std(axis=0)
    sd[sd < 1e-12] = 1.0
    return (qc / sd).T @ (qc / sd) / q.shape[0]


def identifiability_stats(arrays: ModelArrays) -> dict:
    q = arrays.q
    N, K = q.shape
    corr = q_column_correlation(q)

    obs_count = q.sum(axis=0)
    agents_covering = np.array([
        len(np.unique(arrays.agent_idx[q[:, k] > 0])) for k in range(K)])
    alone_count = np.array([
        int((q[q[:, k] > 0].sum(axis=1) == 1).sum()) for k in range(K)])
    gram = q.T @ q
    eig = np.linalg.eigvalsh(gram.astype(np.float64))
    cond = float(eig.max() / max(eig.min(), 1e-12))

    pairs = []
    for i in range(K):
        for j in range(i + 1, K):
            if abs(corr[i, j]) >= CORR_FLAG:
                pairs.append((arrays.skill_keys[i], arrays.skill_keys[j],
                              float(corr[i, j])))

    flags = []
    for k in range(K):
        key = arrays.skill_keys[k]
        if obs_count[k] < MIN_OBS_FRAC * N:
            flags.append((key, f"coverage: only {int(obs_count[k])} obs "
                               f"({obs_count[k]/N:.1%} of steps)"))
        if alone_count[k] < MIN_ALONE_FRAC * obs_count[k]:
            flags.append((key, f"collinearity: sole-skill steps "
                               f"{int(alone_count[k])}/{int(obs_count[k])} "
                               f"— identified mostly through co-occurring "
                               f"skills"))
    return {
        "corr": corr, "obs_count": obs_count,
        "agents_covering": agents_covering, "alone_count": alone_count,
        "gram_condition_number": cond, "high_corr_pairs": pairs,
        "flags": flags,
    }


def identifiability_report(arrays: ModelArrays,
                           theta_recovery: dict | None = None) -> str:
    s = identifiability_stats(arrays)
    K = arrays.n_skills
    per_r = (theta_recovery or {}).get("per_skill_r")

    head = ["| skill | obs | % steps | agents | sole-skill obs | θ r |",
            "|---|---|---|---|---|---|"]
    for k in range(K):
        r = f"{per_r[k]:.3f}" if per_r else "—"
        head.append(
            f"| {arrays.skill_keys[k]} | {int(s['obs_count'][k])} "
            f"| {s['obs_count'][k]/arrays.n_obs:.1%} "
            f"| {int(s['agents_covering'][k])} "
            f"| {int(s['alone_count'][k])} | {r} |")

    corr_lines = ["| | " + " | ".join(k[:12] for k in arrays.skill_keys) + " |",
                  "|" + "---|" * (K + 1)]
    for i in range(K):
        cells = " | ".join(f"{s['corr'][i, j]:+.2f}" for j in range(K))
        corr_lines.append(f"| {arrays.skill_keys[i][:12]} | {cells} |")

    recs = []
    for a, b, c in s["high_corr_pairs"]:
        recs.append(f"- **merge candidate**: `{a}` + `{b}` (col corr "
                    f"{c:+.2f}) — either merge, or add step templates that "
                    f"load on exactly one of the two.")
    for key, msg in s["flags"]:
        recs.append(f"- `{key}` — {msg}.")
    if not recs:
        recs.append("- no flags at current thresholds.")

    return f"""# θ identifiability report

- observations: {arrays.n_obs} steps, {arrays.n_agents} agents, K={K} skills
- Q-gram condition number: **{s['gram_condition_number']:.1f}**
  (rule of thumb: > 30 = worrying collinearity)

## Per-skill coverage

{chr(10).join(head)}

## Q column correlation (over observed steps)

{chr(10).join(corr_lines)}

## Recommendations

{chr(10).join(recs)}

Any taxonomy change (merging skills, adding templates) must re-run the
kill-line experiments of execution doc §3 before being adopted.
"""


def _main() -> None:
    import argparse
    import sys
    from pathlib import Path

    from ..population import build_population, select_pilot_subset
    from ..simulation.synthetic import SyntheticWorld, WorldConfig
    from .dataset import build_arrays

    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=["pilot", "full", "smoke"],
                    default="pilot")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    n_agents = {"pilot": 10, "full": None, "smoke": 6}[args.preset]
    tpt = {"pilot": 8, "full": 8, "smoke": 3}[args.preset]

    grid = build_population()
    agents = (select_pilot_subset(grid, n=n_agents, seed=args.seed)
              if n_agents else grid)
    world = SyntheticWorld(agents, WorldConfig(tasks_per_type=tpt,
                                               seed=args.seed))
    arrays = build_arrays(world.generate(), agents)

    out = Path(args.out or f"results/identifiability_{args.preset}.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(identifiability_report(arrays))
    print(f"[done] -> {out}", file=sys.stderr)


if __name__ == "__main__":
    _main()
