"""Offline boundary tests. Media and browser integration use the separate studio suite."""

from datetime import datetime

import numpy as np
import pytest
from PIL import Image

from studio.__main__ import byte_range
from studio.demo import WINDOWS, Measurement, measure, query
from studio.scene import H, W, frames
from studio.sources import Loopback, Window, iso


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        (None, (0, 9)),
        ("bytes=2-6", (2, 7)),
        ("bytes=-3", (6, 9)),
        ("bytes=6-", (6, 9)),
        ("bytes=5-20", (5, 9)),
    ],
)
def test_single_range(header, expected):
    assert byte_range(header, 9) == expected


@pytest.mark.parametrize(
    "value", ["bytes=2-1", "bytes=9-", "bytes=-0", "bytes=-", "bytes=1-2,4-5", "ftp=0-3"]
)
def test_bad_range(value):
    with pytest.raises(ValueError):
        byte_range(value, 9)


def test_recording_contract(tmp_path):
    assert WINDOWS[1].segment() == {
        "camera": "2",
        "path": "2026/05/14/2/20260514T094200.000Z_11000ms.mp4",
        "startUtc": "2026-05-14T09:42:00.000Z",
        "durationMs": 11000,
    }
    with pytest.raises(ValueError):
        Window(1, 1, 1)
    with pytest.raises(ValueError):
        iso(datetime(2026, 1, 1))
    with pytest.raises(ValueError):
        Loopback().record(WINDOWS[0], tmp_path / "too-long.mp4")


def test_colour_is_measured_without_a_schedule():
    assert measure(Image.new("RGB", (W, H), "#888888"), 1, 3) is None
    sample = next(frames(1, 3, 4))
    a = measure(sample, 1, 7)
    assert a is not None and a.xyxy[0] < 430 < a.xyxy[2]
    assert a.colour[0] > a.colour[1] > a.colour[2]
    # Same pixel input at a different instant/camera gives the same descriptor.
    b = measure(sample, 3, 9)
    assert b is not None and np.allclose(a.colour, b.colour)


def test_rank_gap_abstention_and_seed_are_distinct():
    def m(cam, t, red):
        return Measurement(cam, t, [2, 2, 18, 18], np.array([red, np.sqrt(1 - red**2), 0]))

    seed = m(1, 1, 1)
    rows = [seed, m(2, 1, 1), m(1, 0, 0.3), m(2, 0, 0.8), m(2, 3, 1)]
    result = query(rows, seed, [1, 2], 4)
    first, clicked, gap, last = result["ticks"]
    assert clicked == dict(second=1, frame=31, seed=True)
    assert first["cart_rgb"]["state"] == "unknown"
    assert [v["score"] for v in first["cart_rgb"]["suggestions"]] == [0.8, 0.3]
    assert gap["cart_rgb"] == dict(state="unknown", suggestions=[])
    assert last["cart_rgb"]["state"] == "returned"
    assert "decision" not in last["cart_rgb"]


def test_chirla_excerpt_is_local_and_bounded(tmp_path, monkeypatch):
    import json

    from studio.chirla import interval, prepare

    result = dict(recording="025", cameras=list(range(1, 8)), seed=dict(second=4), ticks=[{}] * 10)
    assert interval(result, None, 4) == (2, 4)
    assert interval(result, 9, 4) == (9, 1)
    with pytest.raises(ValueError):
        interval(result, 0, 31)
    monkeypatch.chdir(tmp_path)
    search = tmp_path / "query.json"
    search.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="private"):
        prepare(search, tmp_path / "shared")
    result["recording"] = "../"
    search.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="CHIRLA recording"):
        prepare(search, tmp_path / ".local" / "out")
    assert not (tmp_path / ".local").exists()


def test_chirla_full_explicit_025_export_boundary(tmp_path, monkeypatch):
    import json

    from studio.chirla import encoded_frames, prepare

    # End of stream is independent of report count. A partial last second is valid.
    for n in [8069, 8094]:
        assert encoded_frames(f"frame=3\nframe={n}\nprogress=end\n", 269) == n
    for data in ["frame=8094", "frame=8040\nprogress=end", "frame=8101\nprogress=end"]:
        with pytest.raises(ValueError, match="report clock"):
            encoded_frames(data, 269)
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "input.json"
    result = dict(recording="025", cameras=list(range(1, 8)), ticks=[{}] * 269)
    for patch, options in [
        (dict(cameras=[3, 4, 6, 7]), {}),
        (dict(recording="026"), {}),
        (dict(ticks=[{}] * 268), {}),
        ({}, dict(start=0)),
        ({}, dict(seconds=12)),
    ]:
        source.write_text(json.dumps(result | patch))
        with pytest.raises(ValueError, match="Full replay"):
            prepare(source, tmp_path / ".local" / "dest", full_025=True, **options)
    assert not (tmp_path / ".local").exists()


def test_observation_export_has_no_embeddings_or_gap_rows():
    from studio.demo import observations

    row = Measurement(1, 3, [5, 7, 14, 24], np.array([1.0, 0.0, 0.0]))
    data = observations([row], WINDOWS)
    samples = {(s["camera"], s["second"]): s for s in data["samples"]}
    assert len(samples) == 91
    assert samples["1", 3] == dict(camera="1", second=3, boxes=[[5, 7, 14, 24]])
    assert samples["1", 4]["boxes"] == []
    assert ("3", 14) not in samples and ("3", 17) in samples
    assert data["resolution"] == [W, H]


def test_chirla_secondary_session_is_playback_only(tmp_path, monkeypatch):
    from studio import chirla

    monkeypatch.chdir(tmp_path)
    used = []
    monkeypatch.setattr(chirla, "_transcode", lambda *args: used.append(args))
    folder = tmp_path / ".local" / "demo"
    target = folder / "session-026"
    for path in (tmp_path / "session-026", folder / "026", folder / "session-025"):
        with pytest.raises(ValueError, match="private"):
            chirla.playback_026(path)
    assert not used
    chirla.playback_026(target)
    assert used == [(target, "026", list(range(1, 8)), 0, 258, "setpts=PTS-STARTPTS", True, None)]
    target.mkdir(parents=True)
    with pytest.raises(ValueError, match="new"):
        chirla.playback_026(target)
    assert len(used) == 1
    for n in (7734, 7755):
        assert chirla.encoded_frames(f"frame={n}\nprogress=end\n", 258) == n
