from benchmarks.coverage import describe


def test_real_camera_activity_respects_each_layout_and_common_clock():
    ticks = {(0, 7): {2, 3}, (0, 8): {3, 4}, (1, 8): {5}, (2, 9): {4}}
    out = describe(ticks, (2, 3, 4, 6), 2)
    assert out["participant_seconds"] == 2 and out["participants"] == 2
    assert out["ticks_with_label"] == 1
    assert out["labelled_cameras"] == [2, 3, 4] and out["labels_by_camera"][6] == 0
    assert out["simultaneous_pairs"] == {"2-3": 1, "3-4": 1}
    assert out["camera_count_per_sighting"] == {2: 2}
