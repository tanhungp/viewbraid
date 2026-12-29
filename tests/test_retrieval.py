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


def test_reuse_loads_observations_once_and_does_not_change_a_previous_result(monkeypatch):
    from types import SimpleNamespace

    import numpy as np

    from mtmc import retrieval, search

    from .test_association import fake_index

    x, seed = fake_index()
    reads = []

    def read(recording, cameras):
        reads.append((recording, cameras))
        return x.obs

    tokens = np.full(x.obs.shape, -1, dtype=int)
    tokens[x.obs.good] = x.token
    motion = SimpleNamespace(token=tokens, confidence=x.obs.conf)
    monkeypatch.setattr(search, "read_obs", read)
    monkeypatch.setattr(search, "detector_kind", lambda *args: "intel")
    monkeypatch.setattr(search, "select_seed", lambda *args: seed)
    monkeypatch.setattr(retrieval, "Motion", lambda *args: motion)
    monkeypatch.setattr(retrieval.Attachment, "read", lambda *args: x.attachment)
    index = search.SearchSession("000", "seven", "listwise")
    a = index.search(1, 4, seed.box)
    b = index.search(1, 1, seed.box)
    assert a != b and a == index.search(1, 4, seed.box)
    strict = index.search(1, 4, seed.box, policy="strict")
    assert strict["policy"] == "strict" and strict["cutoffs"] != a["cutoffs"]
    assert a["ticks"][0]["seed"] and a["ticks"][1]["listwise"]["decision"]["no_eligible"] == 1.0
    assert len(reads) == 1
    with pytest.raises(ValueError):
        index.search(1, 4, seed.box, with_paths=True)
