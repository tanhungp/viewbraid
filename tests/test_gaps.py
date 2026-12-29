import numpy as np
import pytest

from benchmarks.gaps import crossings, intervals, outage, strip, summarize_crossings
from benchmarks.paired_detectors import select, stratify

from .test_metrics import fixture


def test_strip_reindexes_proposals_and_removes_entire_partial_frame_stream():
    measurements = np.array([[t, 0.75, 0, 0, 5, 8] for t in range(4)])
    dense = np.array([[t, 0.75, 0, 0, 5, 8, t // 10 if not t % 10 else -1] for t in range(40)])
    data = dict(
        actual=measurements,
        dense=dense,
        dv=np.arange(4),
        n=4,
        hz=10,
        frames=40,
        labels=np.ones(4),
        lv=np.ones(4),
    )
    masked = strip(data, [(1, 3)])
    assert "labels" not in masked and "lv" not in masked
    assert masked["frames"] == 40 and masked["n"] == 4
    np.testing.assert_array_equal(masked["dv"], [0, 3])
    np.testing.assert_array_equal(masked["dense"][:, 0], np.r_[0:10, 30:40])
    np.testing.assert_array_equal(masked["dense"][[0, 10], 6], [0, 1])
    assert data["dense"][30, 6] == 3


def test_crossings_are_directional_and_skip_removed_times():
    blocks = intervals(112, 20)
    assert blocks == [(18, 38), (46, 66), (74, 94)]
    a, b = crossings(41, blocks)
    np.testing.assert_array_equal(a, [17, 16, 15, 14, 13])
    np.testing.assert_array_equal(b, [66, 67, 68, 69, 70])
    mask = outage(112, blocks)
    assert mask.sum() == 60
    for t in np.flatnonzero(~mask):
        for seq in crossings(t, blocks):
            assert not mask[seq].any() and t not in seq
    with pytest.raises(ValueError):
        crossings(50, blocks)
    with pytest.raises(ValueError):
        intervals(60, 20)


def test_same_clocks_compare_actual_claims_and_missing_evidence():
    a, b = fixture(), fixture()
    for row in (a, b):
        row["box"] = np.array([50, 40, 90, 100])
    targets = np.arange(10, 15)
    b["new"][0, targets] = 99
    b["new"][1, targets] = 0
    v = summarize_crossings([(a, b, [targets])], "new", 0.5)
    assert v["continuous"]["claims"] == 5 and v["removed"]["claims"] == 0
    assert v["removed_minus_continuous"]["delta_pp"] == -100
    b["truth"][2, targets] = False
    z = stratify([(a, b)], "new", "new")
    assert z["lost"]["seconds"] == 5 and z["lost"]["losses"] == 5
    assert z["shared"]["seconds"] == 11 and z["all"]["seconds"] == 16
    assert select(b, "new", 6).sum() == 6
    with pytest.raises(ValueError):
        select(b, "new", 17)
