from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from mtmc.appearance import Probe
from mtmc.diffusion import Diffusion, Gallery
from mtmc.projection import choices, cues, geometry, project

from .test_association import fake_index


def test_no_match_mass_competes_within_a_camera_only():
    z = np.array([0.0, 0.0, 0.0, 1300.0, -1400.0])
    p = choices(z, np.array([1, 2, 1, 5, 5]))
    np.testing.assert_allclose(p, [1 / 3, 0.5, 1 / 3, 1, 0])
    assert np.isfinite(p).all() and not len(choices(z[:0], np.array([], int)))


def test_geometry_does_not_use_overlap_across_views():
    src = np.array([2, 1])
    dest = np.array([1, 1])
    boxes = np.array([[0, 1, 2, 6], [0, 1, 2, 6]])
    extra = [np.zeros(2) for _ in range(3)]
    result = geometry(src, dest, boxes, boxes, *extra)
    np.testing.assert_array_equal(result["source_covered"], [0, 1])
    np.testing.assert_array_equal(result["target_covered"], [0, 1])
    with pytest.raises(ValueError):
        geometry(src, dest, boxes - 1, boxes * 0, *extra)


def test_multiple_source_views_and_no_candidate_preserve_ambiguity():
    x, seed = fake_index()
    net = Diffusion.build(Gallery.build(x), csr_matrix((len(x.time), len(x.time))))
    estimator = SimpleNamespace(logits=lambda fields: np.zeros(len(fields["same"])))
    probe = Probe(replace(seed, t=2), 61)
    i, w = project(net, probe, estimator)
    np.testing.assert_array_equal(i, [2, 3])
    np.testing.assert_allclose(w, [0.5, 0.5])
    complete = cues(net, probe, i, w)
    same = cues(net, probe, i, w, same_only=True)
    assert complete["across_track"].sum() > 0
    for k, values in same.items():
        if k.startswith("same"):
            np.testing.assert_array_equal(values, complete[k])
        else:
            np.testing.assert_array_equal(values, 0)
    missing = Probe(replace(seed, t=1), 31)
    empty = cues(net, missing, *project(net, missing, estimator))
    for values in empty.values():
        np.testing.assert_array_equal(values, 0)
