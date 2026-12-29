import numpy as np

from benchmarks.metrics import matched_volume
from benchmarks.selectivity import curve

from .test_metrics import competing, fixture


def test_every_return_volume_matches_pooled_decisions_including_ties():
    a, b = fixture(), fixture()
    competing(a, "new", 3, 2)
    a["new"][1, 3] = 0.9
    b["new"][2, 3] = -1
    b["new"][0, 3] = 99
    cases = [a, b]
    result = curve(cases, "new")
    assert result["elapsed"] == 32 and result["candidate_seconds"] == 31
    assert result["mean_risk_pct"] > result["minimum_mean_risk_pct"] > 0
    for point in result["points"]:
        ref = matched_volume(cases, "new", point["requested_pct"] * 32 // 100)
        for field in ("claims", "correct", "wrong", "rival", "coverage_pct", "precision_pct"):
            assert point[field] == ref[field]


def test_ideal_order_reaches_zero_excess_even_when_some_candidates_are_wrong():
    q = fixture()
    competing(q, "new", 1, 2)
    q["new"][1, 1] = 0.1
    out = curve([q], "new")
    np.testing.assert_allclose(out["excess_mean_risk_pp"], 0)
