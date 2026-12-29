import numpy as np
import pytest
from scipy.optimize import approx_fprime
from scipy.sparse import csr_matrix

from benchmarks.diffusion import Listwise, fit
from mtmc.appearance import Probe
from mtmc.diffusion import Diffusion, Gallery, Ranker, Settings, competing_mass, retrieval
from mtmc.scene import norm

from .test_association import fake_index


def test_cross_track_neighborhood_and_duplicate_support():
    # One neighbor from a short track and two from the same longer track.
    vectors = np.ones((4, 1))
    labels = np.array([0, 1, 2, 2])
    w = retrieval(vectors, labels, Settings(), batch=2).toarray()
    np.testing.assert_allclose(w.sum(1), 1, atol=1e-7)
    assert not w[labels[:, None] == labels].any()
    assert w[0, 1] / w[0, 2] == pytest.approx(np.sqrt(2))
    empty = retrieval(vectors, np.zeros(4, int), Settings())
    assert empty.nnz == 0
    with pytest.raises(ValueError):
        Settings(neighbors=0)


def test_blockwise_and_full_retrieval_are_equivalent():
    rng = np.random.default_rng(938)
    vectors = norm(rng.normal(size=(31, 8)))
    groups = np.arange(31) // 3
    settings = Settings(neighbors=5)
    w = retrieval(vectors, groups, settings, batch=4).toarray()
    other = retrieval(vectors, groups, settings, batch=1000).toarray()
    np.testing.assert_allclose(w, other, atol=1e-7)
    assert np.all((w > 0).sum(1) == 5)
    scores = vectors @ vectors.T
    scores[groups[:, None] == groups] = -np.inf
    assert np.array_equal(w > 0, scores >= np.sort(scores, axis=1)[:, -5, None])


def test_query_has_no_persistent_effect_and_uses_measurements_only():
    x, seed = fake_index()
    g = Gallery.build(x)
    net = Diffusion.build(g, csr_matrix(g.remote.shape))
    probe = Probe(seed, 4)
    fields = net.fields(probe)
    before = net.fixed(fields)
    _ = net.fields(Probe(seed, 2))
    after = net.fixed(net.fields(probe))
    np.testing.assert_array_equal(before, after)
    np.testing.assert_array_equal(x.expand(before) > -1, x.obs.good)
    assert ((before >= 0) & (before <= 1)).all()
    np.testing.assert_allclose(competing_mass(x, np.arange(len(x.time))), [1, 0, 0, 0, 0])
    with pytest.raises(ValueError):
        Ranker({"wrong": 1}, 1, 0).score(fields)


def test_listwise_gradient_and_multiple_correct_cameras():
    rng = np.random.default_rng(882)
    values = rng.normal(size=(8, 4))
    hit = np.array([True, True, False, False, False, False, True, False])
    group = np.array([0, 0, 0, 1, 1, 2, 2, 2])
    task = Listwise.make(values, hit, group)
    np.testing.assert_allclose(task.target, [0.5, 0.5, 0, 0, 1, 0])
    w = rng.normal(size=4)
    _, actual = task.loss(w, 0.3)
    numeric = approx_fprime(w, lambda a: task.loss(a, 0.3)[0], 1e-7)
    np.testing.assert_allclose(actual, numeric, rtol=1e-5, atol=1e-6)
    with pytest.raises(ValueError):
        Listwise.make(values, ~np.ones(8, bool), group)
    with pytest.raises(ValueError):
        Listwise.make(values, hit, group[::-1])


def test_listwise_identifiable_signal_and_decision_order():
    values = np.tile([[-1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], (12, 1))
    y = values[:, 0] == 1
    model, info = fit(("a", "b"), values, y, np.arange(len(y)) // 3)
    values_by_name = {"b": values[:, 1], "a": values[:, 0]}
    p = model.score(values_by_name)
    assert info["groups"] == 12
    assert p[y].min() > p[~y].max()
    with pytest.raises(ValueError):
        Ranker({"a": 1}, 0, 0)
