import numpy as np
import pytest

from benchmarks.redetect import detections, interleave
from benchmarks.reproduce import PUBLISHED, compare_rows, rows


def test_report_only_replacement_preserves_dense_motion_input_between_ticks():
    source = np.array(
        [
            [0, 0.4, 1, 1, 20, 40, 0],
            [1, 0.7, 2, 2, 19, 41, -1],
            [10, 0.8, 1, 2, 13, 40, 1],
            [11, 0.6, 5, 2, 14, 43, -1],
        ]
    )
    measured = np.array([[1, 0.5, 3, 3, 30, 90], [1, 0.8, 90, 20, 130, 220]])
    changed = interleave(source, measured)
    np.testing.assert_array_equal(changed[:, 0], [1, 10, 10, 11])
    np.testing.assert_array_equal(changed[[0, 3]], source[[1, 3]])
    np.testing.assert_array_equal(changed[1:3, 1:6], measured[:, 1:])
    np.testing.assert_array_equal(changed[1:3, -1], [0, 1])


def test_detector_projection_clips_to_frame_and_reuses_original_minimum_size():
    score, xy = detections(
        np.array([0.7, 0.2, 0.4, 0.19]),
        np.array(
            [
                [0.5, 0.5, 1.2, 1],
                [0.25, 0.25, 0.5, 0.5],
                [0.5, 0.5, 0.001, 0.03],
                [0.5, 0.5, 1, 1],
            ]
        ),
    )
    np.testing.assert_allclose(score, [0.7, 0.2])
    np.testing.assert_array_equal(xy, [[0, 0, 1080, 720], [0, 0, 540, 360]])


def test_reproduction_differences_and_changed_population_are_distinct():
    before = rows(PUBLISHED)
    after = rows(PUBLISHED)
    assert compare_rows(before, after)["changed_rows"] == 0
    after["seven", "draw", "gallery10"]["top1_pct"] = "62.794"
    comparison = compare_rows(before, after)
    assert comparison["changed_rows"] == 1 and comparison["max_top1_delta_pp"] == 1
    after["seven", "draw", "gallery10"]["queries"] = "47"
    with pytest.raises(ValueError):
        compare_rows(before, after)


def test_selectable_click_coverage_is_part_of_the_result():
    before = rows(PUBLISHED)
    after = rows(PUBLISHED)
    for (panel, selection, _), row in after.items():
        if panel == "seven" and selection == "click":
            row["queries"] = "42"
            row["top1_pct"] = "0"
    report = compare_rows(before, after)
    assert report["selectable_denominator_changes"]["seven"]["queries"] == ["41", "42"]
    assert report["max_top1_delta_pp"] == 0
    assert not report["exact_aggregate_replay"]
    assert (report["queries"], report["elapsed"]) == (284, 91314)


def test_partial_detector_overlay_keeps_label_inventory_without_extra_videos(tmp_path, monkeypatch):
    from benchmarks import redetect

    old, new = tmp_path / "original", tmp_path / "changed"
    old.mkdir()
    new.mkdir()
    keys = ["006_1.avi", "006_1.json", "000_1.avi", "000_1.json", "pd.bin"]
    for key in [*keys, "006.manual.npz"]:
        (old / key).write_bytes(b"local")
    monkeypatch.setattr(redetect, "R", old)
    monkeypatch.setattr(redetect, "manifest", lambda **kwargs: keys)
    redetect.attach_inputs(new, ["006"])
    assert (new / "000_1.json").samefile(old / "000_1.json")
    assert (new / "006.manual.npz").samefile(old / "006.manual.npz")
    assert not (new / "000_1.avi").exists()
