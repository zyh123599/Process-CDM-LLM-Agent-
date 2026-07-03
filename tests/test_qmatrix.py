import numpy as np
import pytest

from process_cdm.skills import QMatrix, SKILL_KEYS, perturb_qmatrix
from process_cdm.simulation.synthetic import build_template_qmatrix


def test_from_dict_and_vectors():
    qm = QMatrix.from_dict({
        "step_a": ["tool_selection"],
        "step_b": ["param_construction", "error_recovery"],
    })
    assert qm.n_skills == len(SKILL_KEYS)
    assert qm.q_vector("step_a").sum() == 1
    assert set(qm.skills_of("step_b")) == {"param_construction", "error_recovery"}


def test_empty_row_rejected():
    with pytest.raises(ValueError):
        QMatrix(["r"], np.zeros((1, len(SKILL_KEYS))))


def test_perturbation_flips_and_repairs():
    qm = build_template_qmatrix()
    pq = perturb_qmatrix(qm, flip_frac=0.2, seed=1)
    diff = (pq.matrix != qm.matrix).mean()
    assert 0.05 < diff <= 0.25          # roughly the requested fraction
    assert (pq.matrix.sum(axis=1) > 0).all()  # no empty rows after repair


def test_template_qmatrix_covers_all_skills():
    qm = build_template_qmatrix()
    assert (qm.matrix.sum(axis=0) > 0).all(), "every skill used by >=1 template"
