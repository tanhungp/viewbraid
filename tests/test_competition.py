from itertools import product

import numpy as np
import pytest
from scipy.optimize import check_grad
from scipy.sparse import eye

from benchmarks.competition import Choices, matches
from mtmc.appearance import Probe
from mtmc.competition import (
    alternatives,
    availability,
    predict,
    view_groups,
    with_null,
)
from mtmc.diffusion import Diffusion, Gallery, Ranker
from mtmc.scene import Seed

from .test_association import fake_index


def enumerate_free(weights, *, selected=False):
    """Sum a small rectangular partial matching exactly with a unit unmatched weight."""
    n, m = weights.shape
    mass = 0.0
    free = np.zeros(m)
    for choices in product(range(-1, m), repeat=n):
        used = [j for j in choices if j >= 0]
        if len(set(used)) != len(used):
            continue
        p = np.prod([weights[i, j] for i, j in enumerate(choices) if j >= 0])
        mass += p
        free += p * ((np.arange(m) == choices[0]) if selected else ~np.isin(np.arange(m), used))
    return free / mass


def test_exact_on_trees_including_the_possibility_of_no_source():
    for w in (np.array([[3.0], [2.0], [4.0]]), np.array([[7.0, 3.0, 0.08]]), np.ones((0, 4))):
        g = np.zeros(w.shape[1], int)
        ans = availability(np.log(w), g)
        np.testing.assert_allclose(ans.free, enumerate_free(w))
        assert ans.converged
        target = np.ones(len(g))
        all_rows = np.vstack((target, w))
        exact = enumerate_free(all_rows, selected=True)
        # Condition on each possible assignment of the new row, or no assignment.
        marginal = with_null(np.log(ans.free), g)
        np.testing.assert_allclose(marginal, exact)
        assert marginal.sum() < 1


def test_cyclic_assignments_are_approximate_and_camera_groups_are_separate():
    w = np.array([[0.7, 1.2], [0.5, 0.8]])
    estimate = availability(np.log(w), np.zeros(2, int))
    assert estimate.converged and estimate.residual <= 1e-6
    assert 0 < np.max(abs(estimate.free - enumerate_free(w))) < 0.1
    labels = view_groups(np.array([0, 0, 0, 1]), np.array([2, 3, 2, 2]))
    values = np.log(np.column_stack((w[:, 0], [2, 8], w[:, 1], [1, 3])))
    p = availability(values, labels)
    np.testing.assert_allclose(p.free[[0, 2]], estimate.free)
    np.testing.assert_allclose(p.free[[1, 3]], [1 / 11, 1 / 5])
    np.testing.assert_allclose(p.free, availability(values[::-1], labels).free)
    assert not availability(values, labels, iterations=1).converged
    np.testing.assert_allclose(with_null(np.zeros(4), labels), [1 / 3, 0.5, 1 / 3, 0.5])
    for v in (np.nan, np.inf):
        with pytest.raises(ValueError):
            availability(np.array([[v]]), np.zeros(1, int))


def test_loss_gradient_and_unmatched_source_rows():
    ids = np.array([4, 4, -1, 2, 2])
    np.testing.assert_array_equal(matches(ids, 4, None), ids == 4)
    np.testing.assert_array_equal(matches(ids, 4, 3), ids == 2)
    assert not matches(ids, 4, 0).any() and not matches(ids, 4, 2).any()
    rng = np.random.default_rng(34)
    values = rng.normal(size=(5, 4))
    y = np.array([1, 0, 0, 0, 1], bool)
    view = np.array([0, 0, 1, 2, 2])
    task = Choices.make(values, y, view)
    w = rng.normal(size=4)
    assert check_grad(lambda v: task.loss(v, 1.3)[0], lambda v: task.loss(v, 1.3)[1], w) < 1e-5
    assert task.loss(np.zeros(4), 1.0)[0] == pytest.approx(np.log(18))
    with pytest.raises(ValueError, match="one true match"):
        Choices.make(values, ~y, np.zeros(len(y), int))
    with pytest.raises(ValueError, match="ordered"):
        Choices.make(values, y, view[::-1])


def test_unlabelled_inference_and_empty_source_returns_the_reference():
    x, seed = fake_index()
    net = Diffusion.build(Gallery.build(x), eye(len(x.time), format="csr"))
    probe = Probe(seed, 4)
    ranker = Ranker({k: 1.0 for k in net.fields(probe)}, 0.7, 0.0)
    peers = list(alternatives(net, probe))
    assert [i for i, _ in peers] == [None, 0, 1]
    weights = {k: 0.0 for k in peers[0][1]}
    pred, report = predict(net, ranker, probe, weights)
    np.testing.assert_array_equal(pred["listwise"], ranker.score(net.fields(probe)))
    assert np.all(report.free < 1)
    missing = Probe(Seed(1, 1, seed.box, seed.feat, seed.col), 31)
    pred, report = predict(net, ranker, missing, weights)
    assert report.steps == 0
    np.testing.assert_allclose(pred["competition"], pred["independent"])
    np.testing.assert_allclose(pred["listwise_competition"], pred["listwise"])
