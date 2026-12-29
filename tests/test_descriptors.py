"""The optional visual branch must preserve the frozen candidates exactly."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from mtmc.dino import SHAPE, aligned, pool_tokens, prepare, read_index, resize, save_index
from mtmc.scene import Obs


def test_protected_model_is_offline_by_default(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="unverified"):
        prepare(tmp_path)


def test_patch_bands_exclude_class_and_normalize() -> None:
    tokens = np.zeros((2, 201, 384), dtype="f")
    tokens[:, 0, 1] = 2
    for i in range(4):
        tokens[:, i * 50 + 1 : (i + 1) * 50 + 1, i + 2] = i + 3
    features = pool_tokens(tokens)
    assert features.shape == (2, *SHAPE)
    np.testing.assert_allclose(np.linalg.norm(features, axis=2), 1)
    np.testing.assert_array_equal(features[0].argmax(1), np.arange(1, 6))
    crop = resize(Image.new("RGB", (40, 60), "red"), np.array([0, 0, 39, 59]))
    assert crop.shape == (280, 140, 3)
    assert crop[0, 0].tolist() == [255, 0, 0]


def test_index_checks_slots_and_omits_weak_and_truncated_rows(tmp_path: Path) -> None:
    rows = np.array([[0, 0.1, 1, 1, 9, 9], [1, 0.8, 2, 0, 3, 6], [2, 0.5, 3, 0, 8, 6]])
    vectors = np.random.default_rng(14).standard_normal((len(rows), *SHAPE)).astype("f")
    dest = tmp_path / "xyz_3.dino.npz"
    save_index(dest, rows, vectors)
    cam = np.array([[0], [3]])
    obs = Obs(
        cam,
        np.array([[[0, 0, 0, 0]], [[2, 0, 3, 6]]]),
        np.array([[0], [0.8]]),
        np.empty(0),
        np.empty(0),
    )
    result = aligned("xyz", obs, (3,), tmp_path)
    np.testing.assert_array_equal(result[1, 0], vectors[1])
    assert not result[0].any()
    obs.box[1, 0, 0] += 1
    with pytest.raises(AssertionError):
        aligned("xyz", obs, (3,), tmp_path)
    np.savez(dest, version="different")
    with pytest.raises(ValueError, match="configuration"):
        read_index(dest)


def test_nonfinite_or_misaligned_vectors_are_not_saved(tmp_path: Path) -> None:
    for vec in [np.zeros((0, *SHAPE)), np.full((1, *SHAPE), np.nan)]:
        with pytest.raises(ValueError):
            save_index(tmp_path / "bad.npz", np.zeros((1, 6)), vec)
    assert not list(tmp_path.iterdir())
