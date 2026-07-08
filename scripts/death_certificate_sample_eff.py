#!/usr/bin/env python3
"""§4 real-data sample-efficiency curves under the L1 label.

Trajectory-level subsampling of the training set to 10/20/40/70/100%
(3 seeds each); CDM and GRU trained on each; AUC vs data-volume double
curve on the SAME V1 test set. Reports the crossing and how many times
more data GRU needs to reach CDM@20% (synthetic said ~5x — this decides
whether that holds on real data, Gate C).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from process_cdm.diagnosis.evaluate import split_v1
from process_cdm.diagnosis.model import DiagnosisModel, ModelConfig
from process_cdm.diagnosis.neural import GRUSequenceBaseline
from death_certificate_eval import GRU_GRID, load_arrays  # reuse loader

FRACS = [0.1, 0.2, 0.4, 0.7, 1.0]


def auc(y, p):
    return roc_auc_score(y, p) if len(np.unique(y)) > 1 else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="/mnt/sdb/gm/zyh/tau-bench")
    ap.add_argument("--svi-steps", type=int, default=3000)
    ap.add_argument("--gru-cfg", default=None,
                    help="json dict of the grid-selected GRU config from eval")
    ap.add_argument("--out", default="results/death_certificate")
    args = ap.parse_args()
    t0 = time.time()

    arrays, _ = load_arrays(args.repo)
    tr_idx, te_idx = split_v1(arrays, 0.2, "step", 0)
    y_test = arrays.y[te_idx]
    # trajectory-level pool within the training rows
    train_trajs = np.unique(arrays.traj_idx[tr_idx])
    rows_by = {t: tr_idx[arrays.traj_idx[tr_idx] == t] for t in train_trajs}
    gru_cfg = json.loads(args.gru_cfg) if args.gru_cfg else dict(hidden=32, lr=3e-3, l2=1e-5)

    rows = []
    for frac in FRACS:
        for seed in (0, 1, 2):
            rng = np.random.default_rng(seed)
            k = max(3, int(round(frac * len(train_trajs))))
            chosen = rng.choice(train_trajs, size=k, replace=False)
            sub = np.concatenate([rows_by[t] for t in chosen])
            n = len(sub)

            cdm = DiagnosisModel(ModelConfig(svi_steps=args.svi_steps, seed=seed)
                                 ).fit(arrays, sub)
            a_cdm = auc(y_test, cdm.predict_proba(arrays, te_idx))
            gru = GRUSequenceBaseline(seed=seed, **gru_cfg).fit(arrays, sub)
            a_gru = auc(y_test, gru.predict_proba(arrays, te_idx))
            rows.append({"frac": frac, "seed": seed, "n_train": int(n),
                         "cdm": a_cdm, "gru": a_gru})
            print(f"  frac={frac:<4} seed={seed} n={n:<6} "
                  f"cdm={a_cdm:.4f} gru={a_gru:.4f} ({time.time()-t0:.0f}s)")

    # aggregate mean per frac
    agg = {}
    for frac in FRACS:
        sub = [r for r in rows if r["frac"] == frac]
        agg[frac] = {"n": int(np.mean([r["n_train"] for r in sub])),
                     "cdm": float(np.mean([r["cdm"] for r in sub])),
                     "cdm_std": float(np.std([r["cdm"] for r in sub])),
                     "gru": float(np.mean([r["gru"] for r in sub])),
                     "gru_std": float(np.std([r["gru"] for r in sub]))}
    cdm20 = agg[0.2]["cdm"]
    gru100 = agg[1.0]["gru"]
    gate_c = cdm20 >= gru100 - 0.005

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "sample_eff.json").write_text(json.dumps(
        {"gru_cfg": gru_cfg, "rows": rows, "agg": agg,
         "cdm@20%": cdm20, "gru@100%": gru100,
         "gate_C_pass": bool(gate_c)}, indent=2, default=float))

    # plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    ns = [agg[f]["n"] for f in FRACS]
    ax.errorbar(ns, [agg[f]["cdm"] for f in FRACS],
                yerr=[agg[f]["cdm_std"] for f in FRACS], marker="o", label="Process-CDM")
    ax.errorbar(ns, [agg[f]["gru"] for f in FRACS],
                yerr=[agg[f]["gru_std"] for f in FRACS], marker="s", label="GRU")
    ax.axhline(cdm20, ls="--", c="gray", lw=0.8, label="CDM@20%")
    ax.set_xscale("log")
    ax.set_xlabel("training steps (trajectory-subsampled)")
    ax.set_ylabel("V1 held-out AUC (L1)")
    ax.set_title("τ-bench real-data sample efficiency (L1)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "sample_eff.png", dpi=150)
    print(f"[done] {time.time()-t0:.0f}s  CDM@20%={cdm20:.4f} "
          f"GRU@100%={gru100:.4f}  Gate C {'PASS' if gate_c else 'FAIL'}")


if __name__ == "__main__":
    main()
