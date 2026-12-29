import numpy as np
import pytest

from benchmarks.metrics import (
    calibrate,
    costs,
    decisions,
    matched_per_query,
    matched_volume,
    recovery,
    same_identity_runs,
    summarize,
    windows,
)
from mtmc.evaluate import recovery as published_recovery

CUTS = {n: {"balanced": 0.5, "strict": 0.8} for n in ("gallery10", "new")}


def fixture(seed=7, length=17):
    active = np.arange(length) != seed
    visible = np.ones(length, bool)
    q = {
        "truth": np.stack([active, visible.copy(), visible.copy(), ~visible]),
        "meta": np.asarray([3, seed * 30 + 1, seed, 1, 1]),
        "views": np.zeros((length, 8), bool),
        "recording": np.asarray("025"),
        "omitted": np.zeros(length, bool),
        "unseen": np.asarray(True),
    }
    q["views"][:, 1] = True
    for name in CUTS:
        q[name] = np.stack(
            [
                np.where(active, 1, 99),
                np.where(active, 0.7, -1e6),
                np.where(active, 0, -1),
                np.zeros(length),
            ]
        )
        q["rival_" + name] = np.full(length, -1)
    return q


def competing(q, name, t, pid):
    q[name][0, t] = 99
    q[name][3, t] = 1
    q["rival_" + name][t] = pid


def test_same_rival_streak_breaks_at_competitor_change_and_unknown() -> None:
    ids = np.array([9, 9, 0, 0, 0, 1, -1, 1, 1, 1, 1, 1, -1, -1])
    assert same_identity_runs(ids).tolist() == [2, 3, 1, 5]
    assert not len(same_identity_runs(np.array([], int)))
    q = fixture()
    for t in range(3, 13):
        if t != 7:
            competing(q, "gallery10", t, int(t >= 10))
    result = costs([q], "gallery10", [q["truth"][0]])
    assert result["rival"] == 9
    assert result["longest_same_rival"] == 4
    assert result["longest_wrong"] == 5
    assert result["same_rival_runs"] == 3
    assert result["same_rival_5s_seconds"] == 0
    assert result["wrong_5s_seconds"] == 5


def test_error_visibility_and_abstention_are_separate() -> None:
    q = fixture()
    for t in (6, 8):
        competing(q, "gallery10", t, 7)
    q["truth"][1:3, 9:14] = False
    q["views"][9:14] = False
    for m in CUTS:
        q[m][0, 9:14] = 99
    q["new"][1] = 0
    result = summarize([q], CUTS)["new"]
    e = result["events"]
    assert e["mistake"]["episodes"] == 2
    assert e["mistake"]["visible"] == 1
    assert e["mistake_visible"]["episodes"] == 1
    assert e["mistake"]["accepted_5"] == 0
    assert e["mistake"]["top1_5"] == 1
    assert e["mistake"]["claim_seconds"] == 0
    assert "own_mistake" not in e
    assert result["policy"]["precision_pct"] is None
    assert result["policy"]["f1_pct"] == 0


def test_natural_return_and_omitted_camera_windows_run_outward() -> None:
    q = fixture()
    for group in (slice(5, 7), slice(8, 10)):
        q["truth"][1:3, group] = False
        q["views"][group] = False
        for m in CUTS:
            q[m][0, group] = 99
    q["omitted"][8] = True
    q["views"][10:] = False
    q["views"][10:, 2] = True
    event = list(windows(q, "gallery10", 0.5))
    gaps = [e.slots.tolist() for e in event if e.kind == "gap"]
    assert gaps == [[4, 3, 2, 1, 0], [10, 11, 12, 13, 14]]
    assert [e.gap for e in event if e.kind == "omitted_gap"] == [2]
    assert [e.slots[0] for e in event if e.kind == "camera_change"] == [10]
    assert recovery([q], "new", CUTS)["gap"]["stable_2"] == 2


def test_detector_misses_have_labels() -> None:
    q = fixture()
    q["truth"][2, 8:10] = False
    for m in CUTS:
        q[m][0, 8:10] = 99
    events = recovery([q], "new", CUTS)
    assert "gap" not in events
    assert events["detector_miss"]["first"] == 1


def test_matched_volume_is_label_blind_and_retains_zero_confidence() -> None:
    q = fixture()
    q["new"][1] = 0
    competing(q, "new", 0, 2)
    returned = matched_volume([q], "new", 1)
    assert returned["rival"] == 1 and returned["claims"] == 1
    assert matched_volume([q], "new", 100)["claims"] == 16
    assert not decisions(q, "new", 0.5).any()
    with pytest.raises(ValueError, match="seed"):
        costs([q], "new", [np.ones(17, bool)])
    with pytest.raises(ValueError, match="020"):
        calibrate([q], ["new"])


def test_visible_recovery_matches_original_over_random_masks() -> None:
    rng = np.random.default_rng(17)
    cases = []
    for _ in range(60):
        n = 83
        q = fixture(int(rng.integers(n)), n)
        q["truth"][1] = rng.random(n) < 0.56
        q["truth"][2] = (rng.random(n) < 0.82) & q["truth"][1]
        for name in CUTS:
            q[name][0] = np.where(q["truth"][2] & q["truth"][0], rng.integers(1, 8, n), 99)
            q[name][1] = rng.random(n)
            rival = (rng.random(n) < 0.31) & (q[name][0] != 1) & q["truth"][0]
            q[name][3] = rival
            q["rival_" + name][rival] = 2
        cases.append(q)
    old = published_recovery(cases, "new", 0.5, 0.5)
    new = recovery(cases, "new", CUTS)
    for kind, group in [
        ("return", "gap"),
        ("error", "mistake_visible"),
        ("own_error", "own_mistake_visible"),
    ]:
        for attr, key in [
            ("n", "episodes"),
            ("first", "first"),
            ("any5", "top1_5"),
            ("top5_any5", "top5_5"),
            ("accepted5", "accepted_5"),
            ("stable2", "stable_2"),
        ]:
            assert old[kind + "_" + attr] == new[group][key]


def test_per_query_matched_budget_prevents_cherry_picking_easy_queries() -> None:
    easy, hard = fixture(), fixture()
    for q in (easy, hard):
        q["gallery10"][1, :] = 0
        q["gallery10"][1, 0] = 1
    easy["new"][1] = 0.9
    hard["new"][1] = 0.1
    for t in np.flatnonzero(hard["truth"][0]):
        competing(hard, "new", t, 7)
    qs = [easy, hard]
    pooled = matched_volume(qs, "new", 2)
    within = matched_per_query(qs, "new", "gallery10", 0.5)
    assert pooled["claims"] == within["claims"] == 2
    assert pooled["rival"] == 0 and within["rival"] == 1
    summary = summarize(qs, CUTS)["new"]
    assert summary["by_start"]["no_top1_despite_candidate"] == 1
    assert summary["by_start"]["no_claims"] == 1
    assert summary["matched_per_query"] == within
    assert summary["strict_policy"]["claims"] == 16
