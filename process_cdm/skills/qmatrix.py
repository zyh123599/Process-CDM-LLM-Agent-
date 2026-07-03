"""M3: Q-matrix utilities.

A Q-matrix maps observation units (step templates / steps) to the binary
skill-requirement vector q ∈ {0,1}^K. In production the mapping comes from
the coding-manual → LLM-labeling → double-human-verification pipeline; here
we provide the data structure, conversion helpers and the perturbation
operator used by the V5 robustness ablation (flip 10–30% of entries).
"""

from __future__ import annotations

import numpy as np

from .taxonomy import SKILL_KEYS, skill_index


class QMatrix:
    """Binary skill-requirement matrix over named rows (step templates)."""

    def __init__(self, row_names: list[str], matrix: np.ndarray,
                 skill_keys: list[str] | None = None) -> None:
        self.skill_keys = list(skill_keys or SKILL_KEYS)
        self.row_names = list(row_names)
        m = np.asarray(matrix, dtype=np.int8)
        if m.shape != (len(self.row_names), len(self.skill_keys)):
            raise ValueError(
                f"Q matrix shape {m.shape} does not match "
                f"({len(self.row_names)}, {len(self.skill_keys)})")
        if ((m != 0) & (m != 1)).any():
            raise ValueError("Q matrix entries must be binary")
        if (m.sum(axis=1) == 0).any():
            bad = [self.row_names[i] for i in np.where(m.sum(axis=1) == 0)[0]]
            raise ValueError(f"rows with empty skill set: {bad}")
        self.matrix = m
        self._row_index = {n: i for i, n in enumerate(self.row_names)}

    # -- construction -------------------------------------------------------
    @classmethod
    def from_dict(cls, mapping: dict[str, list[str]],
                  skill_keys: list[str] | None = None) -> "QMatrix":
        """Build from ``{row_name: [skill_key, ...]}``."""
        skill_keys = list(skill_keys or SKILL_KEYS)
        idx = {k: i for i, k in enumerate(skill_keys)}
        rows = list(mapping.keys())
        m = np.zeros((len(rows), len(skill_keys)), dtype=np.int8)
        for r, (name, skills) in enumerate(mapping.items()):
            for s in skills:
                m[r, idx[s]] = 1
        return cls(rows, m, skill_keys)

    # -- accessors -----------------------------------------------------------
    @property
    def n_skills(self) -> int:
        return len(self.skill_keys)

    def q_vector(self, row_name: str) -> np.ndarray:
        return self.matrix[self._row_index[row_name]].astype(np.float64)

    def skills_of(self, row_name: str) -> list[str]:
        q = self.matrix[self._row_index[row_name]]
        return [self.skill_keys[i] for i in np.where(q == 1)[0]]

    def to_dict(self) -> dict[str, list[str]]:
        return {name: self.skills_of(name) for name in self.row_names}

    # -- helpers -------------------------------------------------------------
    @staticmethod
    def skills_to_vector(skills: list[str], n_skills: int | None = None) -> np.ndarray:
        """Convert a list of skill keys (as stored on Step) to a q-vector."""
        k = n_skills or len(SKILL_KEYS)
        q = np.zeros(k, dtype=np.float64)
        for s in skills:
            q[skill_index(s)] = 1.0
        return q


def perturb_qmatrix(qm: QMatrix, flip_frac: float, seed: int = 0) -> QMatrix:
    """V5 robustness operator: flip ``flip_frac`` of Q entries at random.

    Guarantees every row keeps at least one required skill (a row with
    q = 0 is undefined under the model).
    """
    if not 0.0 <= flip_frac <= 1.0:
        raise ValueError("flip_frac must be in [0, 1]")
    rng = np.random.default_rng(seed)
    m = qm.matrix.copy()
    n_total = m.size
    n_flip = int(round(flip_frac * n_total))
    flat = rng.choice(n_total, size=n_flip, replace=False)
    for f in flat:
        r, c = divmod(int(f), m.shape[1])
        m[r, c] = 1 - m[r, c]
    # repair empty rows by restoring one random original skill
    for r in np.where(m.sum(axis=1) == 0)[0]:
        orig = np.where(qm.matrix[r] == 1)[0]
        pick = int(rng.choice(orig)) if len(orig) else int(rng.integers(m.shape[1]))
        m[r, pick] = 1
    return QMatrix(qm.row_names, m, qm.skill_keys)
