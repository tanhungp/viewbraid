"""Bounded offline region comparisons on generated measurements. No models required."""

import json
import sys

import numpy as np
import pytest
from PIL import Image

from mtmc.vision import colour_stripes, crop
from studio import reference as ref
from studio.analysis import CHANGE, DETECTOR
from studio.collection import checksum
from studio.mediafiles import Timing


def fixture(tmp_path, monkeypatch, empty=False):
    root = tmp_path / "generated clips"
    folder = root / "clip-00001"
    folder.mkdir(parents=True)
    path = folder / "video.mp4"
    path.write_bytes(b"timing fixture")
    times = Timing(
        640, 320, 3000, (0, 300_000, 800_000, 1_000_000, 1_300_000, 1_800_000, 2_000_000, 2_800_000)
    )
    monkeypatch.setattr(ref, "timing", lambda _: times)
    samples = [
        dict(
            frame=frame,
            second=sec,
            ptsUs=times.pts_us[frame - 1],
            boxes=[] if empty else [dict(score=0.7, xyxy=[10, 20, 50, 70])],
        )
        for frame, sec in times.samples(125, 3000).items()
    ]
    seg = dict(camera="left", path="clip-00001/video.mp4", durationMs=3000, frameCount=8)
    meta = dict(
        version=1,
        method=DETECTOR,
        recording="object",
        offsetMs=125,
        resolution=[640, 320],
        samples=samples,
        videoSha256=checksum(path),
        **seg,
    )
    obs = folder / "observations.json"
    obs.write_text(json.dumps(meta))
    (folder / "complete.json").write_text(json.dumps({"sha256": checksum(obs)}))
    (root / "archive.json").write_text(
        json.dumps(
            dict(
                version=1,
                recording="object",
                originUtc="2026-05-14T00:00:00.000Z",
                segments=[dict(**seg, startUtc="2026-05-14T00:00:00.125Z")],
                analysis=dict(version=1, method=DETECTOR, files=["clip-00001/observations.json"]),
            )
        )
    )
    return root, path, obs


def test_measured_times_exact_match_and_selection(tmp_path, monkeypatch):
    root, path, _ = fixture(tmp_path, monkeypatch)
    data = ref.load(root)
    seed = ref.choose(data, "left", 2)
    assert seed.frame == 6 and seed.pts_us == 1800000
    assert ref.choose(data, "left", 2, [10, 20, 50, 70]) == seed
    for n in [0, 4, -1]:
        with pytest.raises(ValueError):
            ref.choose(data, "left", n)
    for bad in ["right", "LEFT"]:
        with pytest.raises(ValueError):
            ref.choose(data, bad, 2)
    with pytest.raises(ValueError):
        ref.choose(data, "left", 2, [10, 20, 51, 70])
    selection = dict(
        version=1, recording=data.recording, videoSha256=checksum(path), **seed.fields()
    )
    assert ref.choose(data, "", 0, selection=selection) == seed
    for key, value in (
        ("second", 1.5),
        ("ptsUs", 1800001),
        ("frame", 5),
        ("videoSha256", "stale"),
        ("recording", "other"),
    ):
        with pytest.raises(ValueError):
            ref.choose(data, "", 0, selection={**selection, key: value})


def test_no_detections_or_ambiguous_reference(tmp_path, monkeypatch):
    root, _, _ = fixture(tmp_path, monkeypatch, empty=True)
    data = ref.load(root)
    assert len(data.rows) == 4 and not any(data.rows)
    with pytest.raises(ValueError, match="exactly one"):
        ref.choose(data, "left", 2)
    a = ref.Region("left", 1, (1, 2, 5, 6), 1, 0)
    b = ref.Region("left", 1, (2, 3, 4, 6), 1, 0)
    data.rows[1] = [a, b]
    with pytest.raises(ValueError, match="exactly one"):
        ref.choose(data, "left", 1)
    assert ref.choose(data, "left", 1, [2, 3, 4, 6]) == b


@pytest.mark.parametrize(
    "modified", ["observations", "video", "checksum", "frame", "pts", "path", "duration"]
)
def test_reject_changed_or_untrusted_sources(tmp_path, monkeypatch, modified):
    root, path, obs = fixture(tmp_path, monkeypatch)
    if modified == "video":
        path.write_bytes(b"replacement")
    elif modified in ("frame", "pts"):
        doc = json.loads(obs.read_text())
        doc["samples"][1]["frame" if modified == "frame" else "ptsUs"] = 1
        obs.write_text(json.dumps(doc))
        (obs.parent / "complete.json").write_text(json.dumps({"sha256": checksum(obs)}))
    elif modified == "observations":
        obs.write_text("{}")
    elif modified == "checksum":
        (obs.parent / "complete.json").write_text("{}")
    else:
        src = root / "archive.json"
        doc = json.loads(src.read_text())
        doc["segments"][0].update(
            {"path": "../video.mp4"} if modified == "path" else {"durationMs": 2000000}
        )
        src.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        ref.load(root)


def test_change_requires_an_adjacent_sample_and_new_baseline():
    times = Timing(10, 10, 3000, (0, 1000000, 2000000))
    first = dict(frame=1, second=0, ptsUs=0, boxes=[], baseline=True)
    last = dict(frame=3, second=2, ptsUs=2000000, boxes=[])
    data = dict(samples=[first, last], method=CHANGE)
    with pytest.raises(ValueError, match="adjacent"):
        ref.regions(data, times, "a", 0, 3000)
    last["baseline"] = True
    assert ref.regions(data, times, "a", 0, 3000) == []


def test_sparse_cosine_ranks_and_both_directions():
    def item(camera, sec):
        return ref.Region(camera, sec, (1, 2, 3, 4), sec + 1, sec * 1000000)

    seed = item("A", 2)
    rows = [
        [item(c, 0) for c in "ABCDEFG"],
        [],
        [seed, item("B", 2)],
        [item("B", 3)],
        [item("C", 4)],
    ]
    data = ref.Inputs("demo", "checksum", rows, [])
    doc = ref.template(data)
    vecs = [[0, 2], [1, 0], [0, 3], [2, 0], [-1, 0], [3, 4], [-1, 1], [1, 0], [1, 0], None, [-2, 0]]
    for rec, v in zip(doc["regions"], vecs, strict=True):
        rec["vector"] = v
    vectors = ref.supplied(data, doc)
    ranks = ref.compare(data, seed, vectors, "test", "object_cosine")
    assert "vector" not in json.dumps(ranks)
    t = ranks["ticks"]
    assert t[0]["compared"] == 7 and [r["camera"] for r in t[0]["suggestions"]] == list("BDFAC")
    assert [r["score"] for r in t[0]["suggestions"]] == pytest.approx([1, 1, 0.6, 0, 0])
    assert t[2] == {"second": 2, "seed": True}
    assert all(t[n]["state"] == "unknown" for n in [0, 1, 3, 4])
    assert t[1]["suggestions"] == t[3]["suggestions"] == []
    assert t[4]["suggestions"][0]["score"] == -1
    with pytest.raises(ValueError, match="No descriptor"):
        ref.compare(data, seed, {}, "test", "object_cosine")


@pytest.mark.parametrize(
    "value",
    [[0, 0], [True, True], [1], [1, 2, 3], [1, float("nan")], ["1", "2"], [1, float("inf")]],
)
def test_reject_invalid_descriptors(value, tmp_path, monkeypatch):
    root, _, _ = fixture(tmp_path, monkeypatch)
    data = ref.load(root)
    doc = ref.template(data)
    doc["regions"][0]["vector"] = [1, 2]
    doc["regions"][1]["vector"] = value
    with pytest.raises(ValueError):
        ref.supplied(data, doc)
    with pytest.raises(ValueError):
        ref.supplied(data, {**doc, "inputs": "wrong"})


def test_default_colour_ranks_decoded_regions_and_preserves_existing_model_features(
    tmp_path, monkeypatch
):
    root, _, _ = fixture(tmp_path, monkeypatch)
    data = ref.load(root)
    red = Image.new("RGB", (544, 320), "red")
    blue = Image.new("RGB", (544, 320), "blue")

    def decode(_path, _times, indices, _rgb):
        for frame, sec in indices.items():
            yield frame, sec, (blue if sec == 1 else red).tobytes()

    monkeypatch.setattr(ref, "pixels", decode)
    seed = ref.choose(data, "left", 2)
    vectors = ref.colours(data)
    result = ref.compare(data, seed, vectors, "test", "color_cosine")
    assert [result["ticks"][n]["suggestions"][0]["score"] for n in [1, 3]] == pytest.approx([0, 1])
    descriptor = crop(lambda _: [np.ones(256, dtype="f")], red, (0, 0, 544, 320))
    assert descriptor.shape == (512,)
    np.testing.assert_allclose(descriptor[:256], 1 / 16)
    np.testing.assert_array_equal(
        descriptor[256:], colour_stripes(np.asarray(red.resize((128, 256))))
    )
    assert np.flatnonzero(descriptor[256:]).tolist() == [48, 112, 176, 240]


def test_cli_sidecar_is_private_and_never_replaced(tmp_path, monkeypatch):
    root, path, obs = fixture(tmp_path, monkeypatch)
    features = tmp_path / "features.json"
    monkeypatch.setattr(ref.os, "umask", lambda _: 0)
    monkeypatch.setattr(sys, "argv", ["reference", str(root), "--template", str(features)])
    ref.main()
    doc = json.loads(features.read_text())
    doc["regions"][0]["vector"] = [0, 1]
    features.write_text(json.dumps(doc))
    args = [
        "reference",
        str(root),
        "--camera",
        "left",
        "--second",
        "1",
        "--features",
        str(features),
        "--name",
        "note",
    ]
    monkeypatch.setattr(sys, "argv", args)
    orig = [checksum(f) for f in [path, obs, root / "archive.json"]]
    ref.main()
    saved = root / ("note" + ref.SUFFIX)
    result = saved.read_bytes()
    assert saved.stat().st_mode & 0o077 == 0
    assert not any(t.get("suggestions") for t in json.loads(result)["ticks"])
    with pytest.raises(SystemExit) as code:
        ref.main()
    assert code.value.code == 2 and saved.read_bytes() == result
    assert orig == [checksum(f) for f in [path, obs, root / "archive.json"]]
