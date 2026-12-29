import json
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.failures import describe


def test_unmatched_interruptions_keep_geometry_and_missing_labels_separate():
    box = np.array([0, 0, 10, 10])
    cam = np.ones((5, 1), int)
    who = -np.ones_like(cam)
    scene = SimpleNamespace(
        T=5,
        who=who,
        obs=SimpleNamespace(cam=cam, box=np.tile(box, (5, 1, 1))),
        labels=[[], [(7, 1, box, None)], [(7, 1, 2 * box, None)], [(7, 2, box, None)], []],
    )
    q = dict(
        meta=np.array([7]),
        truth=np.array([[0, 1, 1, 1, 1], [0, 1, 1, 1, 0], [0, 1, 0, 1, 0]], bool),
        test=np.array([[99] * 5, [1] * 5, [0] * 5, [0] * 5]),
        rival_test=np.full(5, -1),
    )
    result = describe(scene, q, "test", 0.1, slice(1, 5))
    json.dumps(result)
    assert result["visible"] == 3 and result["possible"] == 2 and result["unmatched"] == 4
    assert result["geometry"] == dict(
        same_view=2,
        other_view=1,
        no_label=1,
        positive_overlap=2,
        iou_at_least_half=1,
        median_iou=0.625,
        median_area_ratio=0.625,
    )
    with pytest.raises(ValueError, match="seed"):
        describe(scene, q, "test", 0.1, slice(0, 5))
    who[2, 0] = 7
    with pytest.raises(ValueError, match="cache"):
        describe(scene, q, "test", 0.1, slice(1, 5))
