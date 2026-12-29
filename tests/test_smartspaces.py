import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from benchmarks.smartspaces import DEV, HOLDOUT, File, Gap, Simulation, load, screen


def test_split_and_pins() -> None:
    assert [s.scene for s in DEV] == ["073", "070"]
    assert [s.scene for s in HOLDOUT] == ["067", "075", "090"]
    files = [asset for sim in DEV + HOLDOUT for asset in (sim.labels, sim.calibration)]
    assert len({asset.sha256 for asset in files}) == len(files)
    assert all(len(bytes.fromhex(asset.sha256)) == 32 and asset.bytes > 0 for asset in files)


def test_verify_before_reuse_and_before_replacement(tmp_path: Path) -> None:
    payload = b"fixture"
    expected = File(len(payload), hashlib.sha256(payload).hexdigest())
    sim = Simulation("000", expected, expected)

    def fake_fetch(cmd: list[str], *, check: bool) -> None:
        assert check and cmd[-1].endswith(("ground_truth.txt", "calibration_2025_format.json"))
        assert cmd[cmd.index("--max-filesize") + 1] == str(len(payload))
        Path(cmd[-2]).write_bytes(payload)

    with patch("benchmarks.smartspaces.subprocess.run", side_effect=fake_fetch) as fetch:
        with pytest.raises(FileNotFoundError, match="--download"):
            sim.inputs(tmp_path, False)
        fetch.assert_not_called()
        paths = sim.inputs(tmp_path, True)
        assert sim.inputs(tmp_path, False) == paths
        assert sim.inputs(tmp_path, True) == paths
        assert fetch.call_count == 2
        paths[0].write_bytes(b"tamper!")
        with pytest.raises(FileNotFoundError):
            sim.inputs(tmp_path, False)
        fetch.side_effect = lambda cmd, **kw: Path(cmd[-2]).write_bytes(b"invalid")
        with pytest.raises(ValueError, match="SHA-256"):
            sim.inputs(tmp_path, True)
        assert paths[0].read_bytes() == b"tamper!"


def fixture(tmp_path: Path) -> tuple[Path, Path]:
    labels = tmp_path / "test.txt"
    sensors = tmp_path / "test.json"
    h = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    data = dict(
        type="camera",
        homography=h,
        cameraMatrix=[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]],
        attributes=[
            {"name": k, "value": v}
            for k, v in dict(fps="30", frameWidth="1920", frameHeight="1080").items()
        ],
    )
    sensors.write_text(
        json.dumps(
            dict(
                calibrationType="cartesian",
                sensors=[dict(data, id=f"Camera_{n:04}") for n in (12, 7)],
            )
        )
    )
    rows = [f"7 2 {i} 0 1 20 100 8.5 99" for i in range(2, 91)]
    rows.extend(["12 2 30 10 1 20 100 8.5 99", "12 9 60 1901 981 20 100 3 4"])
    labels.write_text("\n".join(reversed(rows)) + "\n")
    return labels, sensors


def test_consistency_and_projection(tmp_path: Path) -> None:
    paths = fixture(tmp_path)
    x = load(*paths)
    assert x.audit["boundary_plus_one"] == 1
    assert x.ticks.tolist() == [28, 58, 88]
    assert x.views[0, 28] == 3
    assert x.camera[0].tolist() == [0, 1]
    assert x.person[0].tolist() == [0, 0]
    assert x.xy[0].tolist() == [[10, 101], [20, 101]]
    assert x.person[-1].tolist() == [0, -1]
    paths[0].write_text("\n".join(reversed(paths[0].read_text().splitlines())))
    y = load(*paths)
    np.testing.assert_array_equal(x.xy, y.xy)


@pytest.mark.parametrize(
    ("before", "after", "error"),
    [
        ("7 2 40 0", "7 2 39 0", "Global hole"),
        ("12 2 30 10", "7 2 30 10", "Duplicate"),
        ("12 2 30 10 1 20 100 8.5", "12 2 30 10 1 20 100 1.5", "Inconsistent"),
        ("12 2 30 10", "13 2 30 10", "Missing camera"),
        ("1901", "1902", "outside"),
        ("12 2 30 10", "12 2 30.1 10", "integer"),
        ("12 9 60 1901", "12 9 60 nan", "integer"),
    ],
)
def test_invalid_labels(tmp_path: Path, before: str, after: str, error: str) -> None:
    labels, sensors = fixture(tmp_path)
    labels.write_text(labels.read_text().replace(before, after))
    with pytest.raises(ValueError, match=error):
        load(labels, sensors)


def test_time_and_geometry(tmp_path: Path) -> None:
    labels, sensors = fixture(tmp_path)
    src = sensors.read_text()
    sensors.write_text(src.replace('"30"', '"25"'))
    with pytest.raises(ValueError, match="clock"):
        load(labels, sensors)
    sensors.write_text(src.replace("[1, 0, 0]", "[0, 0, 0]"))
    with pytest.raises(ValueError, match="calibration"):
        load(labels, sensors)


def test_native_gap_boundary_and_censoring() -> None:
    views = np.zeros((5, 240), dtype=np.uint32)
    views[:4, :30] = 1
    views[0, 90:] = 2  # exactly 60 blank and 150 follow-up frames
    views[1, 89:] = 2
    views[2, 91:] = 2
    views[3, 90:] = 1
    views[4, :30] = 1
    audit, gaps = screen(views, 2)
    assert gaps == [Gap(0, 29, 90, True)]
    assert audit["censored_tails_2s"] == 1
    assert audit["shared_return"]["2_to_5s"] == 1
    assert audit["disjoint_return"] == dict(
        under_2s=1, **{"2_to_5s": 2, "5_to_10s": 0, "10s_plus": 0}
    )
    # Overlap elsewhere changes evidence about coverage, not this event.
    views[4, 5] = 3
    assert screen(views, 2)[1] == [Gap(0, 29, 90, False)]


def test_local_dropouts_and_shared_endpoint_sets() -> None:
    views = np.ones((3, 240), dtype=np.uint32)
    views[0, 10:70] = 2
    views[1, 10:70] = 0
    views[2, 10:70] = 0
    views[2, 41] = 2
    audit, gaps = screen(views, 2)
    assert audit["single_camera_gaps_2s"] == dict(total=3, none=1, partial=1, continuous=1)
    assert audit["immediate_disjoint"] == 2
    assert not gaps
    views[1, :10] = 3
    views[1, 70:] = 6
    audit, gaps = screen(views, 3)
    assert audit["shared_return"]["2_to_5s"] == 1
    assert not gaps


def test_stable_endpoints_need_every_native_frame() -> None:
    views = np.zeros((1, 360), dtype=np.uint32)
    views[0, :150] = 1
    views[0, 210:] = 2
    assert screen(views, 2)[1] == [Gap(0, 149, 210, True, True)]
    views[0, 31] = 0
    audit, gaps = screen(views, 2)
    assert audit["stable_1s_both_sides"] == 1
    assert audit["stable_5s_both_sides"] == 0
    assert gaps == [Gap(0, 149, 210, True, False)]
