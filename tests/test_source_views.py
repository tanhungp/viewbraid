import numpy as np
import pytest

from benchmarks.source_draws import for_camera
from benchmarks.source_views import FOLLOWUP, append_followup, camera_balanced


def test_offgrid_starts_are_stratified_deterministic_and_use_the_shared_clock():
    rows = {i: [(8, 20, 10, 70, 60), (9, 15, 5, 16, 20)] for i in range(1, 70)}
    rows[4].append((6, 5, 5, 40, 40))
    first = list(for_camera("001", 2, rows, 2))
    shuffled = dict(reversed(list(rows.items())))
    assert first == list(for_camera("001", 2, shuffled, 2))
    assert len(first) == 4
    assert [v[0] for v in first] == [6, 8, 8, 8]
    for _, camera, f, *xy in first:
        assert camera == 2 and 1 < f <= 45 and (f - 1) % 30
        assert xy[2] > xy[0] and xy[3] > xy[1]
    allowed = [f for f in rows if (f - 1) % 30 and (f + 14) // 30 < 2]
    for draw, block in zip(first[1:], np.array_split(allowed, 3), strict=True):
        assert draw[2] in block


def test_camera_balanced_rate_pools_people_separately():
    def case(key, cam, ranks):
        return dict(
            meta=np.array([key, 0, 0, cam]),
            test=np.array([ranks]),
            truth=np.ones((2, len(ranks)), bool),
        )

    # Person one has rates 1/4 and 1, person two has one camera at 0.
    rows = [case(1, 1, [1]), case(1, 1, [99, 99, 99]), case(1, 3, [1, 1]), case(2, 4, [5])]
    assert camera_balanced(rows, "test") == dict(
        keys=2, key_views=3, eligible_key_views=3, top1_pct=31.25
    )


def test_followup_preserves_seed_identity_observations_and_original_ranking():
    from .test_metrics import fixture

    first = dict(fixture(), box=np.array([1, 2, 3, 4]))
    next_case = dict(fixture(), box=first["box"].copy())
    previous = first["gallery10"].copy()
    next_case["gallery10"][0, 3] = 3
    for name in FOLLOWUP:
        for prefix in ("", "evidence_", "rival_"):
            next_case[prefix + name] = np.ones(3)
    append_followup(first, next_case)
    np.testing.assert_array_equal(first["gallery10"], previous)
    assert all(k in first for k in FOLLOWUP)
    next_case["box"][0] = 2
    with pytest.raises(AssertionError):
        append_followup(first, next_case)
