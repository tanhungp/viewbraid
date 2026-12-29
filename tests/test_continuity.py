from itertools import product

import numpy as np
import pytest
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from benchmarks.continuity import logistic, purity
from mtmc.appearance import Probe
from mtmc.continuity import Continuation, LocalGallery, adjacent, covariates, expectation
from mtmc.diffusion import Gallery
from mtmc.scene import norm

from .test_association import fake_index


def test_segment_sum_matches_enumeration_with_interleaved_tokens():
    group = np.array([3, 1, 3, 2, 1, 3, 1])
    i, j = adjacent(group)
    np.testing.assert_array_equal(i, [1, 4, 0, 2])
    np.testing.assert_array_equal(j, [4, 6, 2, 5])
    p = np.array([0.2, 0.4, 1.0, 0.0])
    data = np.arange(14).reshape(-1, 2)
    answer = np.zeros_like(data, dtype=float)
    for connected in product((True, False), repeat=len(p)):
        prob = np.where(connected, p, 1 - p).prod()
        label = np.arange(len(data))
        for a, b, keep in zip(i, j, connected, strict=True):
            if keep:
                label[b] = label[a]
        answer += prob * ((label[:, None] == label) @ data)
    np.testing.assert_allclose(expectation(data, group, p), answer)
    np.testing.assert_array_equal(expectation(data, np.arange(len(data)), np.empty(0)), data)
    for bad in (p[:-1], -p, p + 1, p * np.nan):
        with pytest.raises(ValueError):
            expectation(data, group, bad)


def test_no_break_reduces_to_unmodified_pool_and_ambiguous_anchor():
    x, seed = fake_index()
    g = Gallery.build(x)
    p = np.ones(len(adjacent(x.group)[0]))
    continuous = LocalGallery.pool(g, p)
    np.testing.assert_allclose(continuous.mixed, g.mixed, atol=1e-6)
    np.testing.assert_allclose(continuous.remote.toarray(), g.remote.toarray(), atol=1e-6)
    for frame in (1, 4):
        q = Probe(seed, frame)
        np.testing.assert_allclose(continuous.anchor(q), g.anchor(q), atol=1e-6)
    single = LocalGallery.pool(g, 1 - p)
    np.testing.assert_allclose(single.mixed, norm(x.emb["intel"] - g.offset), atol=1e-6)
    assert not np.allclose(single.anchor(Probe(seed, 4)), continuous.anchor(Probe(seed, 4)))


def test_no_unassigned_token_counts_as_a_person():
    ids = np.array([-1, 2, -1, 3, 3, 4, -1, -1])
    group = np.array([0, 0, 0, 0, 0, 1, 2, 2])
    assert purity(ids, group) == dict(
        tracks=3,
        assigned=4,
        mixed=3,
        minority=1,
        changes_across_assigned=1,
        adjacent=1,
        changes_adjacent=0,
    )


def test_standardized_regression_exports_unscaled_log_odds():
    rng = np.random.default_rng(44)
    z = rng.normal(size=(90, 4)) + np.array([0, 5, 2, 0])
    z[:, 1] = 1
    y = (z[:, 3] + rng.normal(size=len(z))) > 0
    w, b = logistic(z, y, 0.1)
    values = StandardScaler().fit_transform(z)
    fit = LogisticRegression(C=0.1, max_iter=1000, random_state=1721).fit(values, y)
    np.testing.assert_allclose(expit(z @ w + b), fit.predict_proba(values)[:, 1], atol=1e-10)
    x, _ = fake_index()
    names, v = covariates(x)
    assert all(not name.endswith("_track") for name in names)
    model = Continuation(list(names), [0.0] * v.shape[1], 0.0, 0.4)
    np.testing.assert_array_equal(model.predict(x), np.full(len(v), 0.5))
    with pytest.raises(ValueError):
        Continuation([], [], 0.0, 0.4).predict(x)
