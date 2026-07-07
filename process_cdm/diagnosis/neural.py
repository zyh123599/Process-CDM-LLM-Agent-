"""P0-3 neural sequence baseline: a GRU over step-feature sequences.

The strongest sanctioned competitor (execution doc v2, P0-3). Unlike the
flat contextual baselines it consumes the full within-trajectory history
— every earlier step's features and observed outcome (through the
prev_fail chain) flow into the hidden state — and unlike the CDM it can
learn arbitrary nonlinear interactions. It has no interpretable skill
profile and no pooling prior, which is exactly the trade-off the V2/V3
comparisons are designed to expose.

Leakage contract: inputs are step features (embedding, q-vector, env
covariates, prev_fail, agent covariates, position); the label array y is
read ONLY at training positions for the loss. prev_fail is an observed
covariate available to every method (the CDM uses it too).

Pure JAX (CPU fine at this scale), no torch/optax dependency; Adam is
hand-rolled. Deterministic given the seed.
"""

from __future__ import annotations

from functools import partial

import numpy as np

import jax
import jax.numpy as jnp

from .baselines import BaselinePredictor
from .dataset import ModelArrays


# ---------------------------------------------------------------------------
# sequence tensor assembly
# ---------------------------------------------------------------------------

def build_sequence_tensors(arrays: ModelArrays) -> dict:
    """Pack step rows into (T, L, F) padded per-trajectory sequences.

    Returns dict with X (T, L, F), y (T, L), valid (T, L) and row_pos
    (N, 2) mapping each flat row index -> (trajectory slot, time index).
    """
    N = arrays.n_obs
    T = arrays.n_trajs
    order = np.argsort(arrays.traj_idx, kind="stable")  # rows already grouped; be safe
    L = int(np.bincount(arrays.traj_idx, minlength=T).max())

    feats = np.concatenate([
        arrays.emb,
        arrays.qn,
        arrays.z,
        arrays.prev_fail.reshape(-1, 1),
        arrays.agent_features[arrays.agent_idx],
    ], axis=1)
    F = feats.shape[1] + 1  # + normalized position

    X = np.zeros((T, L, F))
    y = np.zeros((T, L))
    valid = np.zeros((T, L), dtype=bool)
    row_pos = np.zeros((N, 2), dtype=np.int64)

    t_counter = np.zeros(T, dtype=np.int64)
    for r in order:
        ti = arrays.traj_idx[r]
        t = t_counter[ti]
        t_counter[ti] += 1
        X[ti, t, :-1] = feats[r]
        X[ti, t, -1] = t / max(1, L - 1)
        y[ti, t] = arrays.y[r]
        valid[ti, t] = True
        row_pos[r] = (ti, t)
    return {"X": X, "y": y, "valid": valid, "row_pos": row_pos, "L": L, "F": F}


# ---------------------------------------------------------------------------
# GRU forward + Adam
# ---------------------------------------------------------------------------

def _init_params(key, F: int, H: int) -> dict:
    ks = jax.random.split(key, 7)
    g_in = np.sqrt(2.0 / (F + H))
    g_h = np.sqrt(1.0 / H)
    return {
        "Wz": jax.random.normal(ks[0], (F, H)) * g_in,
        "Wr": jax.random.normal(ks[1], (F, H)) * g_in,
        "Wh": jax.random.normal(ks[2], (F, H)) * g_in,
        "Uz": jax.random.normal(ks[3], (H, H)) * g_h,
        "Ur": jax.random.normal(ks[4], (H, H)) * g_h,
        "Uh": jax.random.normal(ks[5], (H, H)) * g_h,
        "bz": jnp.zeros(H), "br": jnp.zeros(H), "bh": jnp.zeros(H),
        "wo": jax.random.normal(ks[6], (H,)) * g_h,
        "bo": jnp.zeros(()),
    }


def _gru_logits(params: dict, X: jnp.ndarray) -> jnp.ndarray:
    """X: (T, L, F) -> logits (T, L)."""
    Xt = jnp.swapaxes(X, 0, 1)  # (L, T, F)
    H = params["bz"].shape[0]
    h0 = jnp.zeros((X.shape[0], H))

    def step(h, x):
        z = jax.nn.sigmoid(x @ params["Wz"] + h @ params["Uz"] + params["bz"])
        r = jax.nn.sigmoid(x @ params["Wr"] + h @ params["Ur"] + params["br"])
        hh = jnp.tanh(x @ params["Wh"] + (r * h) @ params["Uh"] + params["bh"])
        h = (1.0 - z) * h + z * hh
        return h, h @ params["wo"] + params["bo"]

    _, logits = jax.lax.scan(step, h0, Xt)      # (L, T)
    return jnp.swapaxes(logits, 0, 1)           # (T, L)


def _bce(params, X, y, mask, l2):
    logits = _gru_logits(params, X)
    ll = y * jax.nn.log_sigmoid(logits) + (1 - y) * jax.nn.log_sigmoid(-logits)
    loss = -(ll * mask).sum() / jnp.clip(mask.sum(), 1.0)
    reg = sum(jnp.sum(p ** 2) for p in jax.tree_util.tree_leaves(params))
    return loss + l2 * reg


@partial(jax.jit, static_argnames=("lr", "l2"))
def _adam_step(params, m, v, t, X, y, mask, lr, l2):
    g = jax.grad(_bce)(params, X, y, mask, l2)
    b1, b2, eps = 0.9, 0.999, 1e-8
    m = jax.tree_util.tree_map(lambda a, b: b1 * a + (1 - b1) * b, m, g)
    v = jax.tree_util.tree_map(lambda a, b: b2 * a + (1 - b2) * b * b, v, g)
    mh = jax.tree_util.tree_map(lambda a: a / (1 - b1 ** t), m)
    vh = jax.tree_util.tree_map(lambda a: a / (1 - b2 ** t), v)
    params = jax.tree_util.tree_map(
        lambda p, a, b: p - lr * a / (jnp.sqrt(b) + eps), params, mh, vh)
    return params, m, v


class GRUSequenceBaseline(BaselinePredictor):
    """GRU next-step success predictor; see module docstring."""

    name = "gru_sequence"

    def __init__(self, hidden: int = 32, steps: int = 500, lr: float = 5e-3,
                 l2: float = 1e-5, seed: int = 0, val_frac: float = 0.1,
                 patience: int = 8, eval_every: int = 10):
        self.hidden, self.steps, self.lr, self.l2 = hidden, steps, lr, l2
        self.seed, self.val_frac = seed, val_frac
        self.patience, self.eval_every = patience, eval_every

    def fit(self, arrays: ModelArrays, train_idx: np.ndarray) -> "GRUSequenceBaseline":
        seq = build_sequence_tensors(arrays)
        self._seq = seq
        X = jnp.asarray(seq["X"])
        y = jnp.asarray(seq["y"])

        # position masks: train rows, further split into fit/val for early stop
        rng = np.random.default_rng(self.seed)
        train_idx = np.asarray(train_idx)
        is_val_row = rng.random(len(train_idx)) < self.val_frac
        fit_mask = np.zeros(seq["y"].shape, dtype=bool)
        val_mask = np.zeros(seq["y"].shape, dtype=bool)
        rp = seq["row_pos"]
        fr, vr = train_idx[~is_val_row], train_idx[is_val_row]
        fit_mask[rp[fr, 0], rp[fr, 1]] = True
        val_mask[rp[vr, 0], rp[vr, 1]] = True
        fit_mask_j, val_mask_j = jnp.asarray(fit_mask, dtype=jnp.float32), \
            jnp.asarray(val_mask, dtype=jnp.float32)

        params = _init_params(jax.random.PRNGKey(self.seed), seq["F"], self.hidden)
        m = jax.tree_util.tree_map(jnp.zeros_like, params)
        v = jax.tree_util.tree_map(jnp.zeros_like, params)

        val_loss = jax.jit(lambda p: _bce(p, X, y, val_mask_j, 0.0))
        best, best_params, bad = np.inf, params, 0
        for t in range(1, self.steps + 1):
            params, m, v = _adam_step(params, m, v, t, X, y, fit_mask_j,
                                      lr=self.lr, l2=self.l2)
            if t % self.eval_every == 0 and val_mask.any():
                vl = float(val_loss(params))
                if vl < best - 1e-4:
                    best, best_params, bad = vl, params, 0
                else:
                    bad += 1
                    if bad >= self.patience:
                        break
        self.params_ = best_params if val_mask.any() else params
        return self

    def predict_proba(self, arrays: ModelArrays, idx: np.ndarray) -> np.ndarray:
        if arrays.n_obs != self._seq["row_pos"].shape[0]:
            raise ValueError("predict_proba must receive the same arrays fit() saw")
        logits = np.asarray(_gru_logits(self.params_, jnp.asarray(self._seq["X"])))
        rp = self._seq["row_pos"][np.asarray(idx)]
        return 1.0 / (1.0 + np.exp(-logits[rp[:, 0], rp[:, 1]]))
