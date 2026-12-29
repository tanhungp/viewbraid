import numpy as np
import pytest

from benchmarks import policy
from benchmarks.study import load_cases, store_private
from mtmc.confidence import Confidence, evidence
from mtmc.runtime import store_json


def test_set_confidence_does_not_modify_the_rank_or_mask():
    rng = np.random.default_rng(3157)
    n = 125
    scores = rng.random((n, 4))
    active = rng.random(scores.shape) > 0.2
    active[1] = False
    active[0] = False
    values = np.where(active, scores, -1e6)
    valid = active.any(axis=1)
    correct = (rng.random(n) < values.max(1) * 0.6) & valid
    possible = correct | ((rng.random(n) > 0.7) & valid)
    q = {
        "recording": np.asarray("020"),
        "truth": np.stack([np.arange(n) != 0, possible, possible, ~possible]),
    }
    raw = np.stack(
        [
            np.where(correct, 1, 99),
            values.max(1),
            np.where(valid, np.argmax(values, axis=1), -1),
            np.zeros(n),
        ]
    )
    for name in ("association", "association_generic", "permuted", "gallery10", "generic"):
        q[name] = raw.copy()
        if name not in ("gallery10", "generic"):
            q["evidence_" + name] = evidence(values, active)
    cuts = {"gallery10": {"balanced": 0.13, "strict": 0.94}}
    params = policy.fit(
        [q], ["association", "association_generic", "permuted", "gallery10", "generic"], cuts
    )
    assert params["cutoffs"]["generic"] == cuts["gallery10"]
    assert params["cutoffs"]["association"] == params["cutoffs"]["permuted"]
    for method in ("association", "association_generic", "permuted"):
        np.testing.assert_array_equal(q[method][[0, 2, 3]], raw[[0, 2, 3]])
        np.testing.assert_array_equal(q[method], q["association"])
        np.testing.assert_allclose(q["post_" + method].sum(1), 1)
        np.testing.assert_array_equal(q["post_" + method][1], [0, 0, 1])
        assert q[method][1, 1] == -1e6
        assert policy.audit([q], method)["winner"]["n"] == valid.sum()
    q["recording"] = np.asarray("006")
    with pytest.raises(ValueError):
        policy.train_confidence([q], "association")


def test_evidence_handles_singletons_and_masked_values():
    raw = np.array([[0.31], [np.nan], [1.0], [0.0]])
    f = evidence(raw, np.array([[True], [False], [True], [True]]))
    np.testing.assert_allclose(f[:, 0], [0.31, 0, 1, 0])
    assert np.isfinite(f).all()
    with pytest.raises(ValueError):
        evidence(raw, np.ones_like(raw, dtype=bool))
    with pytest.raises(ValueError):
        Confidence(np.ones((3, 2)), np.ones(3))


def test_reliability_bins_preserve_endpoints():
    result = policy.reliability(np.array([False, True, True]), np.array([0.0, 1.0, 0.5]))
    assert result["brier"] == pytest.approx(0.25 / 3)
    assert result["ece"] == pytest.approx(0.5 / 3)
    assert [r["bin"] for r in result["bins"]] == [0, 5, 9]


def test_private_numeric_case_round_trip(tmp_path):
    folder = tmp_path / "020_four"
    dest = folder / "0000.npz"
    store_private(dest, {"example": np.array([1.25, 2.5])})
    store_json(folder / "index.json", dict(recording="020", layout="four", queries=1))
    _, rows = load_cases(tmp_path, "020", "four")
    np.testing.assert_array_equal(rows[0]["example"], [1.25, 2.5])
    assert dest.stat().st_mode & 0o777 == 0o600
