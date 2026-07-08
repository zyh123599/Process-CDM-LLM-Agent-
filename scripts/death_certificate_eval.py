#!/usr/bin/env python3
"""§3 death-certificate evaluation: V1/V3, all methods, clustered bootstrap.

Runs ONLY after the pre-registration commit (labels + gates). Protocol is
unchanged from the synthetic pipeline; only the label (L1) differs. V2 is
excluded (2 agents). Fairness budget: GRU gets an 8-config grid + 3-seed
best-config rerun; CDM gets 3 SVI restarts (best final ELBO). LLM-direct
is excluded — the only reachable API proxy returns HTTP 403 — and this is
recorded, not silently dropped.

Emits results/death_certificate/eval.json for the report/gate step.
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

from process_cdm.diagnosis.baselines import (ContextualLogistic, EmbeddingMatch,
                                             GlobalSuccessRate, LinUCBRidge,
                                             TaskTypeSuccessRate)
from process_cdm.diagnosis.dataset import build_arrays
from process_cdm.diagnosis.evaluate import split_v1, split_v3
from process_cdm.diagnosis.model import DiagnosisModel, ModelConfig
from process_cdm.diagnosis.neural import GRUSequenceBaseline
from process_cdm.embedding import EmbeddingPipeline
from process_cdm.scenarios.taubench import TAUBENCH_REPO_DEFAULT, make_agent_spec
from process_cdm.scenarios.taubench_labels import relabel_file

SOURCES = [
    ("gpt-4o-retail.json", "retail", "gpt-4o", "gpt-4o"),
    ("gpt-4o-airline.json", "airline", "gpt-4o", "gpt-4o"),
    ("sonnet-35-new-retail.json", "retail", "sonnet-35", "sonnet-35-new"),
    ("sonnet-35-new-airline.json", "airline", "sonnet-35", "sonnet-35-new"),
]
GRU_GRID = [dict(hidden=h, lr=lr, l2=l2)
            for h in (16, 32) for lr in (3e-3, 1e-2) for l2 in (1e-5, 1e-4)]


def load_arrays(repo: str, label: str = "L1"):
    trajs, agents = [], {}
    for fname, domain, aid, backbone in SOURCES:
        trajs += relabel_file(Path(repo) / "historical_trajectories" / fname,
                              domain, aid, repo, label=label)
        agents[aid] = make_agent_spec(aid, backbone)
    EmbeddingPipeline(cache_dir="data/taubench/emb_cache").embed_trajectories(trajs)
    observed = sorted({sk for t in trajs for s in t.steps for sk in s.q_skills})
    return build_arrays(trajs, list(agents.values()), skill_keys=observed), trajs


def auc(y, p):
    return roc_auc_score(y, p) if len(np.unique(y)) > 1 else float("nan")


def fit_cdm_best(arrays, train_idx, svi_steps, restarts=3):
    best, best_elbo = None, np.inf
    for s in range(restarts):
        m = DiagnosisModel(ModelConfig(svi_steps=svi_steps, seed=s)).fit(arrays, train_idx)
        elbo = float(m._losses[-1])
        if elbo < best_elbo:
            best, best_elbo = m, elbo
    return best, best_elbo


def fit_gru_grid(arrays, train_idx, msel_val_idx, seed_final=(0, 1, 2)):
    """8-config grid selected on a held-out slice of TRAIN, then the best
    config is rerun over 3 seeds. Returns (predict_fn_test, meta)."""
    scored = []
    for cfg in GRU_GRID:
        bl = GRUSequenceBaseline(seed=0, **cfg).fit(arrays, train_idx)
        v = auc(arrays.y[msel_val_idx], bl.predict_proba(arrays, msel_val_idx))
        scored.append((v, cfg))
    scored.sort(key=lambda t: -(t[0] if t[0] == t[0] else -9))
    best_cfg = scored[0][1]
    models = [GRUSequenceBaseline(seed=s, **best_cfg).fit(arrays, train_idx)
              for s in seed_final]
    return models, {"grid": [(round(v, 4), c) for v, c in scored],
                    "best_cfg": best_cfg}


def clustered_bootstrap(y, p_a, p_b, traj_ids, n=1000, seed=0):
    """95% CI of AUC(a) - AUC(b), resampling whole trajectories."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(traj_ids)
    rows_by = {t: np.where(traj_ids == t)[0] for t in uniq}
    point = auc(y, p_a) - auc(y, p_b)
    gaps = []
    for _ in range(n):
        samp = rng.choice(uniq, size=len(uniq), replace=True)
        rows = np.concatenate([rows_by[t] for t in samp])
        yb = y[rows]
        if len(np.unique(yb)) < 2:
            continue
        gaps.append(auc(yb, p_a[rows]) - auc(yb, p_b[rows]))
    lo, hi = np.percentile(gaps, [2.5, 97.5])
    return {"point": point, "ci_lo": float(lo), "ci_hi": float(hi)}


def eval_split(arrays, train_idx, test_idx, svi_steps, marg_gamma, tag, budget):
    y_test = arrays.y[test_idx]
    traj_ids = arrays.traj_idx[test_idx]
    preds, meta = {}, {}

    t0 = time.time()
    cdm, elbo = fit_cdm_best(arrays, train_idx, svi_steps)
    preds["process_cdm"] = cdm.predict_proba(arrays, test_idx, marginalize_gamma=marg_gamma)
    meta["cdm_best_elbo"] = elbo
    budget["cdm_fits"] += 3

    # model-selection val slice from TRAIN for GRU config choice
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(train_idx))
    cut = int(0.85 * len(train_idx))
    tr2, msel = train_idx[perm[:cut]], train_idx[perm[cut:]]
    gru_models, gru_meta = fit_gru_grid(arrays, tr2, msel)
    gp = np.mean([m.predict_proba(arrays, test_idx) for m in gru_models], axis=0)
    preds["gru_sequence"] = gp
    meta["gru"] = gru_meta
    budget["gru_fits"] += len(GRU_GRID) + 3

    for bl in (ContextualLogistic(), EmbeddingMatch(), GlobalSuccessRate(),
               TaskTypeSuccessRate(), LinUCBRidge()):
        bl.fit(arrays, train_idx)
        preds[bl.name] = bl.predict_proba(arrays, test_idx)

    aucs = {k: auc(y_test, p) for k, p in preds.items()}
    best_bl = max((v, k) for k, v in aucs.items()
                  if k != "process_cdm" and v == v)
    ci = clustered_bootstrap(y_test, preds["process_cdm"], preds[best_bl[1]],
                             traj_ids)
    print(f"[{tag}] cdm={aucs['process_cdm']:.4f} best_bl={best_bl[1]}"
          f" {best_bl[0]:.4f} gap={ci['point']:+.4f} "
          f"CI[{ci['ci_lo']:+.4f},{ci['ci_hi']:+.4f}] ({time.time()-t0:.0f}s)")
    return {"tag": tag, "n_test": int(len(test_idx)),
            "aucs": aucs, "best_baseline": best_bl[1],
            "gap_vs_best": ci, "meta": meta,
            "auc_spread": float(max(aucs.values()) - min(
                v for v in aucs.values() if v == v))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=TAUBENCH_REPO_DEFAULT)
    ap.add_argument("--svi-steps", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/death_certificate")
    args = ap.parse_args()
    t0 = time.time()

    arrays, trajs = load_arrays(args.repo)
    print(f"[data] {arrays.n_obs} steps, {arrays.n_agents} agents, "
          f"K={arrays.n_skills}, L1 rate {arrays.y.mean():.4f}")
    budget = {"cdm_fits": 0, "gru_fits": 0,
              "note": "LLM-direct excluded: API proxy returns HTTP 403"}

    tr1, te1 = split_v1(arrays, 0.2, "step", args.seed)
    v1 = eval_split(arrays, tr1, te1, args.svi_steps, None, "V1", budget)

    held = [tt for tt in arrays.task_types
            if tt.endswith("_exchange") or tt.endswith("_update")]
    tr3, te3 = split_v3(arrays, held)
    v3 = eval_split(arrays, tr3, te3, args.svi_steps, True, "V3", budget)
    v3["heldout_types"] = held

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval.json").write_text(json.dumps({
        "label": "L1", "l1_positive_rate": float(arrays.y.mean()),
        "n_steps": int(arrays.n_obs), "n_trajs": len(trajs),
        "n_agents": arrays.n_agents, "skills": arrays.skill_keys,
        "V1": v1, "V3": v3, "budget": budget,
        "wall_s": time.time() - t0}, indent=2, default=float))
    print(f"[done] {time.time()-t0:.0f}s -> {out/'eval.json'}")


if __name__ == "__main__":
    main()
