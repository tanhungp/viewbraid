"""Collection contracts independent of optional FFmpeg, model downloads and research media."""

import json
from pathlib import Path

import pytest

from studio import collection
from studio.analysis import change, detector
from studio.collection import Clip, Collection, discover, inspect, manifest, prepare
from studio.mediafiles import Timing


def make_doc(root, **kwargs):
    payload = {
        "version": 1,
        "clock": "elapsed",
        "recording": "sample",
        "segments": [{"path": "Room A.mp4", "camera": "A", "startMs": 50}],
        **kwargs,
    }
    path = root / "archive.json"
    path.write_text(json.dumps(payload))
    return path


def test_clocks_and_direct_import(tmp_path):
    file = tmp_path / "Room A.mp4"
    file.touch()
    assert discover(file, False, None).clips == [Clip(file, "1", 0)]
    with pytest.raises(ValueError, match="No clock"):
        discover(tmp_path, False, None)
    assert discover(tmp_path, True, "demo").clips == [Clip(file, "Room-A", 0)]
    (tmp_path / "Room-A.mov").touch()
    with pytest.raises(ValueError, match="Duplicate"):
        discover(tmp_path, True, None)
    path = make_doc(tmp_path)
    assert discover(path, False, None).clips == [Clip(file, "A", 50)]
    with pytest.raises(ValueError, match="Omit"):
        discover(tmp_path, True, None)
    with pytest.raises(ValueError, match="prepared archive"):
        manifest(make_doc(tmp_path, search="results.json"))


@pytest.mark.parametrize(
    "name",
    [
        "../elsewhere.mp4",
        "file:///clip.mov",
        "/dev/video0",
        "https://example.invalid/a.mp4",
        "a\\b.mp4",
        "./c.mp4",
        "folder//clip.mp4",
        "",
    ],
)
def test_source_is_a_real_local_file(tmp_path, name):
    with pytest.raises(ValueError, match="relative paths"):
        manifest(make_doc(tmp_path, segments=[{"camera": "A", "path": name, "startMs": 0}]))


def test_missing_bad_and_linked_input(tmp_path):
    path = make_doc(tmp_path)
    with pytest.raises(ValueError, match="Missing"):
        manifest(path)
    (tmp_path / "Room A.mp4").symlink_to(path)
    with pytest.raises(ValueError, match="symbolic link"):
        manifest(path)
    unsupported = tmp_path / "clip.xyz"
    unsupported.touch()
    with pytest.raises(ValueError, match="Unsupported video"):
        discover(unsupported, False, None)
    with pytest.raises(ValueError, match="single archive clock|one clock"):
        manifest(
            make_doc(tmp_path, segments=[{"camera": "A", "path": "Room A.mp4", "startUtc": None}])
        )
    unsupported.with_suffix(".mp4").touch()
    with pytest.raises(ValueError, match="startMs"):
        manifest(
            make_doc(
                tmp_path,
                segments=[
                    {"camera": "A", "path": unsupported.with_suffix(".mp4").name, "startMs": True}
                ],
            )
        )


def test_utc_partition_and_manifest(tmp_path):
    filename = "2026/05/14/cam_a/20260514T094200.125Z_4500ms.mp4"
    file = tmp_path / filename
    file.parent.mkdir(parents=True)
    file.touch()
    clock = "2026-05-14T09:42:00.125Z"
    spec = discover(tmp_path, False, "room")
    assert spec.origin == collection.utc(clock)
    assert spec.clips == [Clip(file, "cam_a", spec.origin, 4500)]
    with pytest.raises(ValueError, match="preserve"):
        discover(tmp_path, True, None)
    segment = {"path": filename, "camera": "cam_a", "startUtc": clock}
    path = make_doc(tmp_path, clock="utc", originUtc=clock, segments=[segment])
    assert manifest(path).clips == spec.clips
    with pytest.raises(ValueError, match="disagrees"):
        manifest(
            make_doc(
                tmp_path, clock="utc", originUtc=clock, segments=[{**segment, "durationMs": 3000}]
            )
        )


def test_presentation_clock_never_uses_a_future_frame():
    source = Timing(768, 432, 2140, (0, 350000, 800000, 913000, 1390000, 1800000, 1930000))
    assert source.samples(125, 2140) == {3: 1, 6: 2}
    assert source.samples(0, 2000) == {1: 0, 4: 1}
    assert source.samples(100, 500) == {}
    with pytest.raises(ValueError, match="sub-1 fps"):
        Timing(768, 432, 3000, (0, 2000000)).samples(0, 3000)


def test_inspect_rejects_overlaps_and_clock_conflicts(tmp_path, monkeypatch):
    monkeypatch.setattr(collection, "timing", lambda _: Timing(640, 360, 500, (0, 300000)))

    def sample(*clips):
        return Collection(tmp_path, "room", None, "manifest", list(clips))

    a = Clip(tmp_path / "a.mp4", "cam", 0)
    b = Clip(tmp_path / "b.mp4", "cam", 499)
    with pytest.raises(ValueError, match="Overlapping"):
        inspect(sample(a, b), True)
    with pytest.raises(ValueError, match="declares"):
        inspect(sample(Clip(a.path, "cam", 0, 1000)), False)
    with pytest.raises(ValueError, match="Duplicate"):
        inspect(sample(a, a), False)
    assert inspect(sample(a), True).clips[0].duration == 500


def test_pixel_change_is_measured_not_a_probability():
    before = bytes([100]) * 192 * 108
    assert change(before, before, 768, 432) == []
    after = bytearray(before)
    after[192:384] = bytes([124]) * 192
    after[0] = 123
    assert change(before, bytes(after), 768, 432) == [{"xyxy": [0, 4, 768, 8], "score": 1 / 108}]


def test_missing_detector_fails_locally(tmp_path, monkeypatch):
    import mtmc.download

    monkeypatch.setattr(mtmc.download, "R", tmp_path)
    with pytest.raises(ValueError, match="Missing or unverified pd.xml"):
        detector()
    assert not list(tmp_path.iterdir())


def test_interrupted_commit_resume_and_tamper(tmp_path, monkeypatch):
    files = [tmp_path / f"input {i}.mov" for i in (1, 2)]
    for item in files:
        item.write_bytes(b"original")
    out = tmp_path / "private archive"
    calls = []

    def copy(path: Path, output: Path, info):
        calls.append(path)
        if len(calls) == 2:
            raise KeyboardInterrupt()
        output.write_bytes(b"silent")
        return info

    monkeypatch.setattr(collection, "timing", lambda _: Timing(320, 240, 1000, (0, 500000)))
    monkeypatch.setattr(collection, "proxy", copy)
    data = Collection(
        tmp_path, "demo", None, "aligned", [Clip(p, str(i), 0, 1000) for i, p in enumerate(files)]
    )
    with pytest.raises(KeyboardInterrupt):
        prepare(data, out, "none", False)
    assert not (out / "archive.json").exists()
    assert not (out / "clip-00002").exists()
    assert not list(out.glob(".preparing-*"))
    with pytest.raises(ValueError, match="new output"):
        prepare(data, out, "none", False)
    with pytest.raises(ValueError, match="matching incomplete"):
        prepare(data, out, "motion", True)
    files[0].write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        prepare(data, out, "none", True)
    files[0].write_bytes(b"original")
    part = out / "clip-00001" / "video.mp4"
    part.write_bytes(b"unexpected")
    with pytest.raises(ValueError, match="changed"):
        prepare(data, out, "none", True)
    part.write_bytes(b"silent")
    prepare(data, out, "none", True)
    assert calls == [files[0], files[1], files[1]]
    saved = json.loads((out / "archive.json").read_text())
    assert len(saved["segments"]) == 2 and "analysis" not in saved
    assert all(f.read_bytes() == b"original" for f in files)
    with pytest.raises(ValueError, match="matching incomplete"):
        prepare(data, out, "none", True)
