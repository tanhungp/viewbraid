import json
import shutil

import pytest

from benchmarks.package import policies
from mtmc.confidence import Confidence
from mtmc.model_io import MODELS
from mtmc.retrieval import METHODS, load_policy
from mtmc.trajectory import Models


def test_model_policies_are_available_for_every_method():
    root = MODELS / "association"
    info = json.loads((root / "policy.json").read_text())
    assert info["training"] == ["000", "004"] and info["calibration"] == "020"
    Models.read(root, "intel")
    for layout in ("four", "seven"):
        for method in METHODS:
            data = load_policy(root, method, layout, "intel")
            Confidence.load(data["confidence"])
            assert data["cutoffs"]["dev_queries_visible"] > 0
    with pytest.raises(ValueError, match="Detector"):
        load_policy(root, "diffusion", "seven", "another")
    with pytest.raises(ValueError, match="Unknown"):
        load_policy(root, "invalid", "seven", "intel")


def test_inference_declines_mixed_parameter_files(tmp_path):
    root = tmp_path / "copy"
    shutil.copytree(MODELS / "association", root)
    (root / "edge.npz").write_bytes(b"altered")
    with pytest.raises(ValueError, match="edge.npz"):
        load_policy(root, "listwise", "seven", "intel")


def test_export_requires_matching_calibration_and_models(tmp_path):
    data = dict(calibration="020", settings=dict(models={"weights": "author"}), layout="seven")
    (tmp_path / "seven.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="calibration"):
        policies(tmp_path, "seven", dict(models={"weights": "other"}), ("listwise",))
