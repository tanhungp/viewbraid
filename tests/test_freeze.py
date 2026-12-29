import json
from pathlib import Path

import pytest

from benchmarks.freeze import FROZEN, copy, paths, verify
from benchmarks.package import build
from benchmarks.study import bundle_digest
from mtmc.model_io import MODELS


def test_fitted_parameters_match_calibration_and_exclude_queries(tmp_path: Path):
    manifest = verify(FROZEN)
    assert set(manifest["sha256"]) == {str(p) for p in paths()}
    assert {p.relative_to(FROZEN) for p in FROZEN.rglob("*") if p.is_file()} == {
        *paths(),
        Path("manifest.json"),
    }
    assert manifest["training"] == ["000", "004"] and manifest["calibration"] == ["020"]
    private = tmp_path / "runs"
    copy(FROZEN, private, capture=False)
    scratch = private / "prefix" / "020_seven" / "0000.npz"
    scratch.parent.mkdir()
    scratch.write_bytes(b"private")
    duplicate = tmp_path / "capture"
    copy(private, duplicate, capture=True)
    assert verify(duplicate) == manifest
    assert not (duplicate / scratch.relative_to(private)).exists()
    broken = duplicate / "quality" / "seven.json"
    settings = json.loads(broken.read_text())
    settings["calibration"] = "006"
    broken.write_text(json.dumps(settings))
    with pytest.raises(ValueError, match="calibration"):
        verify(duplicate)
    with pytest.raises(FileExistsError):
        copy(FROZEN, duplicate, capture=False)


@pytest.mark.parametrize("suffix", ["", "-rt"])
def test_cli_parameters_are_derived_from_frozen_study(tmp_path: Path, suffix: str):
    build(
        FROZEN / ("models" + (suffix or "-v1")),
        FROZEN / ("policies" + suffix),
        tmp_path,
        layouts=["four", "seven"],
        detector="rtdetr" if suffix else "intel",
        prefix=FROZEN / ("prefix" + suffix),
        diffusion=FROZEN / ("diff-models" + suffix),
        reliability=FROZEN / ("validity" + suffix),
        quality=FROZEN / ("quality" + suffix),
    )
    assert bundle_digest(tmp_path) == bundle_digest(
        MODELS / ("association-rtdetr" if suffix else "association")
    )
