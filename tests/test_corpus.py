import json
from pathlib import Path

import numpy as np

from benchmarks.corpus import CAMERAS, RECORDINGS, SPLITS
from mtmc.download import ROOT, manifest
from mtmc.model_io import MODELS


def test_recordings_are_disjoint_and_original_files_frozen() -> None:
    assert len(RECORDINGS) == len(set(RECORDINGS)) == 10
    assert set(SPLITS["primary"]).isdisjoint(SPLITS["fit"] + SPLITS["calibrate"])
    base = manifest()
    study = manifest(study=True)
    assert len(base) == 76
    assert sum(i["bytes"] for i in base.values()) == 4_796_296_582
    assert base.items() <= study.items()
    assert not any(k.startswith(SPLITS["primary"] + SPLITS["same_day"]) for k in base)
    for cam in CAMERAS:
        assert f"000_{cam}.avi" in study
    assert len(json.loads((ROOT / "manifests/metadata.json").read_text())) == 4


def test_frozen_models_are_packaged() -> None:
    for layout, count in [("four", 4), ("seven", 7)]:
        with np.load(MODELS / f"routes_{layout}.npz", allow_pickle=False) as archive:
            assert len(archive["cameras"]) == count
            assert np.isfinite(archive["table"]).all()
    for name in ("appearance.npz", "reranker.npz", "cutoffs.json"):
        assert (MODELS / name).is_file()


def test_published_volume_does_not_count_selectable_clicks_twice() -> None:
    folder = Path(__file__).resolve().parents[1] / "benchmarks/published"
    data = json.loads((folder / "metrics.json").read_text())
    rows = [
        data[p][s]["all"]["gallery10"]
        for p in ("four", "seven", "transfer")
        for s in ("draw", "midpoint", "fallback")
    ]
    assert sum(r["queries"] for r in rows) == 284
    assert sum(r["elapsed"] for r in rows) == 91314
    view = data["seven"]["draw"]["all"]["gallery10"]
    assert tuple(view[k] for k in ("queries", "visible", "possible", "top1", "top3", "top5")) == (
        48,
        10932,
        9566,
        6974,
        8013,
        8449,
    )


def test_interruption_windows_exclude_seed_and_incomplete_followup():
    from benchmarks.occlusions import Interruption

    # A six-frame interruption can begin and end within one report second.
    event = Interruption(1, 17, 26, 33, (), (), False, 0)
    assert event.seed_second == 1
    assert event.missing == 6
    np.testing.assert_array_equal(event.window(7), [2, 3, 4, 5, 6])
    assert event.window(6) is None
    event = Interruption(2, 12, 1, 61, (), (), True, 5)
    np.testing.assert_array_equal(event.window(7), [2, 3, 4, 5, 6])


def test_all_seventy_streams_and_author_event_files_are_pinned():
    study = manifest(study=True)
    assert len(study) == 145
    assert sum(v["bytes"] for v in study.values()) == 9_088_450_315
    for s in RECORDINGS:
        for c in CAMERAS:
            assert {f"{s}_{c}.avi", f"{s}_{c}.json"} <= study.keys()
    files = json.loads((ROOT / "manifests/occlusions.json").read_text())
    assert len(files) == 87
    assert sum(v["bytes"] for v in files.values()) == 355726
    audit = Path(__file__).resolve().parents[1] / "benchmarks/results/occlusions.json"
    counts = json.loads(audit.read_text())["totals"]
    assert counts["brief"]["events"] == 941
    assert counts["brief"]["other_camera_entire"] == 609
    assert counts["multiple_people"]["events"] == 116
