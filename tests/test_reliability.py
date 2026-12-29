import numpy as np
import pytest

from benchmarks.quality import attach
from mtmc.appearance import matrix
from mtmc.confidence import QUALITY_FIELDS, Confidence, evidence, quality_evidence
from mtmc.reliability import measurement_fields

from .test_association import fake_index


def test_box_quality_is_query_independent():
    x, _ = fake_index()
    f = measurement_fields(x)
    assert "candidates" not in f and "same_camera" not in f
    assert len(matrix(f)) == len(x.time)
    np.testing.assert_array_equal(f["height_sd"], 0)
    np.testing.assert_allclose(f["conf_mean"], 0.9)


def test_measured_slot_quality_preserves_ranking_and_unknown():
    raw = np.array([[0.1, 0.8], [0.0, 0.0], [0.9, 0.2]])
    active = np.array([[True, True], [False, False], [True, True]])
    index = np.array([1, -1, 0])
    before = evidence(raw, active)
    box = np.array([[0.3, 0.4], [-1, -1], [0.96, 0.9]])
    q = {}
    for m in ("diffusion", "listwise"):
        q[m] = np.stack([np.array([1, 99, 2]), raw.max(1), index, np.zeros(3)])
        q["evidence_" + m] = before
        q["rival_" + m] = np.array([-1, -1, 3])
    attach(q, box)
    aug = q["evidence_quality_listwise"]
    np.testing.assert_allclose(aug[:, -2], [0.4, 0, 0.96])
    np.testing.assert_array_equal(aug[:, :-2], before)
    np.testing.assert_array_equal(q["quality_diffusion"], q["diffusion"])
    q["quality_diffusion"][1] = 0.5
    assert q["diffusion"][1, 0] == 0.8
    model = Confidence(np.ones((3, len(QUALITY_FIELDS))), np.zeros(3))
    reloaded = Confidence.load(model.export())
    np.testing.assert_array_equal(reloaded.predict(aug)[1], [0, 0, 1])
    with pytest.raises(ValueError):
        reloaded.predict(before)
    with pytest.raises(ValueError):
        quality_evidence(before, np.array([1, -1, 10]), box)


def test_confidence_cannot_silently_change_the_feature_order():
    m = Confidence(np.ones((3, len(QUALITY_FIELDS))), np.zeros(3))
    payload = m.export()
    payload["fields"].reverse()
    with pytest.raises(ValueError):
        Confidence.load(payload)
