import numpy as np

from benchmarks.drift import report, sensitivity, spanned

from .test_metrics import CUTS, competing, fixture


def test_drift_is_measured_on_identical_slots_even_when_abstaining():
    q = fixture()
    for i in range(11, 16):
        competing(q, "gallery10", i, int(i < 14))
    q["new"][1, 11:13] = 0
    competing(q, "new", 13, 1)
    got = report([q], CUTS)["gallery10"]
    assert got["longest_wrong"]["seconds"] == 5
    region = got["longest_single_rival"]
    assert region["seconds"] == 3
    assert region["outcomes"]["new"] == dict(
        top1=2,
        top5=2,
        claims=1,
        correct=0,
        unknown=2,
        rival=1,
        same_as_reference_rival=1,
        unmatched=0,
    )
    assert spanned([fixture()], CUTS, "new", False) is None


def test_participant_sensitivity_removes_all_correlated_queries_at_once():
    a, b = fixture(), fixture()
    b["meta"][0] = 4
    competing(a, "new", 2, 9)
    competing(b, "gallery10", 2, 9)
    competing(b, "gallery10", 4, 9)
    out = sensitivity([a, a, b], "new")
    assert out["keys"] == 2 and out["keys_better"] == out["keys_worse"] == 1
    assert out["gained_seconds"] == out["lost_seconds"] == 2
    assert out["key_mean_delta_pp"] == 3.125
    np.testing.assert_allclose(out["leave_one_key_out_pp"], [-6.25, 12.5])
    assert sensitivity([a], "new")["leave_one_key_out_pp"] is None
