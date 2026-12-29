from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.diagnostics import align, coverage, localization

from .test_metrics import fixture


def test_strata_share_one_clock_and_count_both_costs_and_gains():
    left = fixture(length=10)
    right = fixture(length=12)
    left["box"] = right["box"] = np.asarray([10, 20, 50, 80])
    for q in (left, right):
        q["views"][:, 1] = False
        q["views"][:, 3] = True
    left["views"][3] = False
    right["views"][3, 3] = False
    right["views"][3, 1] = True
    left["truth"][1:3, 3] = False
    left["omitted"][3] = True
    left["truth"][2, 1] = False
    left["new"][0, [1, 3]] = 99
    right["new"][0, 2] = 99
    data = coverage([(left, right)], ("new",))
    assert data["excluded_tail"] == {"four": 0, "seven": 2}
    strata = data["strata"]
    assert strata["shared_label"]["seconds"] == 8
    assert strata["extra_label_only"]["seconds"] == 1
    assert strata["rescued_measurement"]["methods"]["new"]["gains"] == 1
    assert strata["shared_measurement"]["methods"]["new"]["losses"] == 1
    assert strata["any_label"]["methods"]["new"]["gains"] == 2
    right["truth"][2, 4] = False
    with pytest.raises(ValueError, match="nested"):
        align(left, right)


def test_localization_grading_never_changes_the_predicted_slot():
    q = fixture(seed=0, length=4)
    q["new"][0, 1:] = 99
    q["truth"][2, 1:] = False
    q["truth"][1, 3] = False
    boxes = np.tile([0, 0, 10, 20], (4, 1, 1))
    label = [(3, 2, np.asarray([0, 0, 10, 8]), None)]
    sc = SimpleNamespace(
        labels=[label, label, label, []], obs=SimpleNamespace(cam=np.full((4, 1), 2), box=boxes)
    )
    maps = {30: np.array([[3], [3], [6], [-1]]), 50: np.array([[3], [-1], [6], [-1]])}
    grouped, data = localization(sc, q, "new", maps, 0.5)
    assert grouped[30]["correct"] == 1 and grouped[50]["correct"] == 0
    assert grouped[30]["rival"] == grouped[50]["rival"] == 1
    assert grouped[50]["unmatched"] == 2 and grouped[50]["unlabelled"] == 1
    assert data == [(0.4, 2.5)]
