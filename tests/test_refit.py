import json

import numpy as np

from scripts.check_refit import arrays_equal, canonical


def test_refit_compares_the_actual_detector_and_every_cutoff(tmp_path):
    p = tmp_path / "models-v1" / "fit.json"
    p.parent.mkdir()
    p.write_text('{"training": ["000", "004"]}')
    first = canonical(p, "old")
    assert first["detector"] == "intel"
    p.write_text(json.dumps(dict(first, detector="different")))
    assert canonical(p, "new") != first
    q = tmp_path / "policy.json"
    data = dict(cutoffs={"balanced": 0.25}, settings={"models": {"fit.json": "old"}})
    q.write_text(json.dumps(data))
    control = canonical(q, "old")
    assert canonical(q, "new") != control
    data["settings"]["models"]["fit.json"] = "new"
    q.write_text(json.dumps(data))
    assert canonical(q, "new") == control
    data["cutoffs"]["balanced"] += 1e-12
    q.write_text(json.dumps(data))
    assert canonical(q, "new") != control


def test_uncompressed_and_compressed_storage_can_agree_but_dtypes_matter(tmp_path):
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    np.savez(a, x=np.arange(10))
    np.savez_compressed(b, x=np.arange(10))
    assert arrays_equal(a, b)
    np.savez(b, x=np.arange(10, dtype=float))
    assert not arrays_equal(a, b)
