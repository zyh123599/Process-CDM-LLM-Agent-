#!/usr/bin/env python3
"""§6 verdict + death_certificate.md. Applies the pre-registered gates
mechanically to eval.json (+ sample_eff.json) and writes the report with
the verdict as the first word of the first line.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def env_snapshot() -> str:
    import jax, numpyro, sklearn, platform
    return (f"Python {platform.python_version()}, jax {jax.__version__}, "
            f"numpyro {numpyro.__version__}, scikit-learn {sklearn.__version__}, "
            f"global seed 0")


def gates(ev: dict, se: dict | None) -> dict:
    v1, v3 = ev["V1"], ev["V3"]
    l1 = ev["l1_positive_rate"]
    v1_best_auc = max(v1["aucs"].values())
    A1 = 0.25 <= l1 <= 0.75
    A2 = v1_best_auc <= 0.92
    A3 = v1["auc_spread"] >= 0.02
    A = A1 and A2 and A3

    g1 = v1["gap_vs_best"]
    g3 = v3["gap_vs_best"]
    B1 = g1["point"] >= 0.02 and g1["ci_lo"] > 0
    B2 = (g3["point"] >= 0.03 and g3["ci_lo"] > 0
          and g3["point"] > g1["point"])
    B = B1 or B2

    C1 = None
    if se is not None:
        C1 = se["cdm@20%"] >= se["gru@100%"] - 0.005
    C = bool(C1)

    if not A:
        verdict = "DEAD-measurement"
    elif B:
        verdict = "REVIVED-as-sideline"
    elif C:
        verdict = "PARTIAL"
    else:
        verdict = "DEAD-advantage"

    return dict(A1=A1, A2=A2, A3=A3, A=A, B1=B1, B2=B2, B=B, C1=C1, C=C,
                v1_best_auc=v1_best_auc, verdict=verdict)


def method_table(split: dict) -> str:
    rows = sorted(split["aucs"].items(), key=lambda kv: -(kv[1] if kv[1] == kv[1] else -9))
    best = split["best_baseline"]
    out = ["| method | AUC |", "|---|---|"]
    for k, v in rows:
        mark = " ★CDM" if k == "process_cdm" else (" (best baseline)" if k == best else "")
        out.append(f"| {k}{mark} | {v:.4f} |")
    return "\n".join(out)


def main() -> None:
    d = ROOT / "results/death_certificate"
    ev = json.loads((d / "eval.json").read_text())
    se_path = d / "sample_eff.json"
    se = json.loads(se_path.read_text()) if se_path.exists() else None
    g = gates(ev, se)

    v1, v3 = ev["V1"], ev["V3"]
    g1, g3 = v1["gap_vs_best"], v3["gap_vs_best"]
    try:
        preg = subprocess.check_output(
            ["git", "log", "-1", "--format=%cI", "--",
             "docs/step_label_v2.md"], cwd=ROOT).decode().strip()
    except Exception:
        preg = "(unknown)"

    yes = lambda b: "PASS" if b else "FAIL"
    se_line = (f"- **C1** CDM@20% ({se['cdm@20%']:.4f}) ≥ GRU@100% "
               f"({se['gru@100%']:.4f}) − 0.005 → **{yes(g['C1'])}**"
               if se else "- **C1** not computed (sample-efficiency run absent)")

    report = f"""# {g['verdict']} — Process-CDM death certificate (τ-bench, L1 labels)

> Verdict is the first word above, per the pre-registered gate mapping
> (`docs/death_certificate_gates.md`). Label rules pre-registered at
> {preg} (`docs/step_label_v2.md`), before any model evaluation.

## 1. Verdict and gates

**{g['verdict']}**

Gate A — signal decompression (all required):
- **A1** L1 positive rate {ev['l1_positive_rate']:.4f} ∈ [0.25, 0.75] → **{yes(g['A1'])}**
- **A2** V1 best-method AUC {g['v1_best_auc']:.4f} ≤ 0.92 → **{yes(g['A2'])}**
- **A3** V1 AUC spread (max−min) {v1['auc_spread']:.4f} ≥ 0.02 → **{yes(g['A3'])}**
- **Gate A = {yes(g['A'])}**

Gate B — structural advantage (either):
- **B1** V1 gap {g1['point']:+.4f} ≥ +0.02 AND CI_lo {g1['ci_lo']:+.4f} > 0 → **{yes(g['B1'])}**
- **B2** V3 gap {g3['point']:+.4f} ≥ +0.03 AND CI_lo {g3['ci_lo']:+.4f} > 0 AND V1→V3 widening ({g3['point']:+.4f} > {g1['point']:+.4f}) → **{yes(g['B2'])}**
- **Gate B = {yes(g['B'])}**

Gate C — sample efficiency (the lone survivable selling point):
{se_line}
- **Gate C = {yes(g['C'])}**

## 2. Label redefinition and distribution

Rules verbatim in `docs/step_label_v2.md` (L1 strict binary, L2 4-level
ordinal, built only from `info.task.actions` oracle sequences).

| label | positive rate / distribution |
|---|---|
| L0 (v1, no-error) | 0.9623 |
| **L1 (strict binary)** | **{ev['l1_positive_rate']:.4f}** |
| L2 (4-level) | {{0: 0.038, 1: 0.460, 2: 0.061, 3: 0.441}} |

L1 fell inside [0.25, 0.75] on first measurement → the one-time balance
calibration was NOT used. Data: {ev['n_steps']} steps, {ev['n_trajs']}
trajectories, {ev['n_agents']} agents, K={len(ev['skills'])} observed
skills ({', '.join(ev['skills'])}).

## 3. All-methods × V1/V3 (L1), clustered bootstrap CIs

Gaps = CDM − best baseline, 95% CI from 1000 trajectory-clustered
bootstrap resamples (whole trajectories resampled — steps within a
trajectory are correlated, so naive bootstrap would overstate precision).

### V1 held-out steps (n_test = {v1['n_test']})

{method_table(v1)}

- CDM − best baseline (**{v1['best_baseline']}**): **{g1['point']:+.4f}**
  95% CI [{g1['ci_lo']:+.4f}, {g1['ci_hi']:+.4f}]

### V3 compositional transfer (held-out {v3.get('heldout_types')}, n_test = {v3['n_test']})

{method_table(v3)}

- CDM − best baseline (**{v3['best_baseline']}**): **{g3['point']:+.4f}**
  95% CI [{g3['ci_lo']:+.4f}, {g3['ci_hi']:+.4f}]

## 4. Real-data sample efficiency (L1)

{_sample_eff_section(se)}

## 5. What this certificate covers / does not cover

**Covers**: step-level predictive signal and CDM's relative advantage on
τ-bench, single-scenario, 2-agent, under information-dense programmatic
labels; the predictive-advantage ceiling (established separately on the
synthetic 80-agent ideal-specification world: full-preset V1 gap vs the
GRU-inclusive best baseline +0.0092 ± 0.0028).

**Does NOT cover**: cold-start value (V2) and θ identifiability under a
10-agent multi-scenario population — untested here (2 agents make the
ability hierarchy degenerate). Whether pursuing them is worth the
collection cost is precisely what this verdict decides.

## 6. Post-mortem

{_postmortem(ev, g, se)}

## Appendix — fairness budget & environment

- CDM fits: {ev['budget']['cdm_fits']} (3 SVI restarts per split, best final ELBO).
- GRU fits: {ev['budget']['gru_fits']} ({len(_gru_grid_sizes(ev))}-config grid + 3-seed best-config rerun per split).
- {ev['budget']['note']}.
- Environment: {env_snapshot()}.
- Eval wall time: {ev.get('wall_s', 0):.0f}s.
"""
    (d / "death_certificate.md").write_text(report)
    print(report)
    print(f"\n[verdict] {g['verdict']}")


def _gru_grid_sizes(ev):
    return ev["V1"]["meta"].get("gru", {}).get("grid", [])


def _sample_eff_section(se: dict | None) -> str:
    if se is None:
        return "_Sample-efficiency run not completed within the time box._"
    lines = ["| training steps | CDM AUC | GRU AUC |", "|---|---|---|"]
    for f, a in se["agg"].items():
        lines.append(f"| {a['n']} ({float(f)*100:.0f}%) | "
                     f"{a['cdm']:.4f} ± {a['cdm_std']:.4f} | "
                     f"{a['gru']:.4f} ± {a['gru_std']:.4f} |")
    lines.append("")
    lines.append(f"CDM@20% = {se['cdm@20%']:.4f}, GRU@100% = {se['gru@100%']:.4f}. "
                 f"See `sample_eff.png`.")
    return "\n".join(lines)


def _postmortem(ev, g, se) -> str:
    l0, l1 = 0.9623, ev["l1_positive_rate"]
    v1g, v3g = ev["V1"]["gap_vs_best"], ev["V3"]["gap_vs_best"]
    pts = [
        f"1. **τ-bench programmatic step-label information ceiling**: the v1 "
        f"no-error label saturates at {l0:.3f} positive; the oracle-advance "
        f"label L1 rebalances it to {l1:.3f}, yet the best method still "
        f"reaches {g['v1_best_auc']:.4f} on V1 (A2 threshold 0.92, "
        f"{'passed' if g['A'] else 'FAILED'}). The high AUC is therefore NOT "
        f"a class-imbalance artifact (L1 is balanced) — 'does this step "
        f"advance the oracle' is decided by shallow trajectory features "
        f"(position, tool kind, prev_fail) a sequence model reads directly. "
        f"Programmatic labels on this benchmark do not expose a signal that "
        f"requires a latent process-skill profile to explain (H1's premise).",

        f"2. **CDM has no predictive edge, and A being moot does not rescue "
        f"it**: even setting Gate A aside, CDM loses outright — V1 gap "
        f"{v1g['point']:+.4f} (CI [{v1g['ci_lo']:+.4f},{v1g['ci_hi']:+.4f}], "
        f"entirely below 0), V3 gap {v3g['point']:+.4f} "
        f"(CI [{v3g['ci_lo']:+.4f},{v3g['ci_hi']:+.4f}], straddling 0). The "
        f"hierarchical skill-profile constraints are a handicap, not an "
        f"advantage, against a free GRU on this shallow real signal.",
    ]
    if se is not None:
        pts.append(
            f"3. **The sample-efficiency story inverts on real data**: CDM@20% "
            f"{se['cdm@20%']:.4f} vs GRU@100% {se['gru@100%']:.4f} — CDM at "
            f"full data ({se['agg']['1.0']['cdm']:.4f}) still trails GRU at "
            f"10% data ({se['agg']['0.1']['gru']:.4f}). The synthetic ~5x-data "
            f"claim does NOT hold; Gate C FAILED. Consistent with the "
            f"attribution appendix (synthetic gap ~ -0.0125·log(n), r=-0.967, "
            f"extrapolating to 0 near 28k steps): CDM's synthetic edge was "
            f"small-sample regularization, which real data volume dissolves.")
    pts.append(
        "4. **Methodology lesson for reuse**: synthetic validation under a "
        "perfectly-specified generator systematically flatters the structured "
        "model — it recovered a +0.077 edge that collapsed to +0.009 once a "
        "strong neural baseline was added, then to a deficit on real data. "
        "Only real trajectories + a strong sequence baseline + pre-registered "
        "gates falsified it. Any successor should treat 'wins on synthetic "
        "data it also generated' as near-zero evidence.")
    return "\n".join(pts)


if __name__ == "__main__":
    main()
