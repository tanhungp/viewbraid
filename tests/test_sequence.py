from itertools import product

import numpy as np
import pytest
from scipy.optimize import approx_fprime
from scipy.special import logsumexp

from benchmarks.sequence import TrainingGraph
from mtmc.appearance import Probe
from mtmc.sequence import Parameters, allowed, marginalize, observations, transitions
from mtmc.topology import Topology

from .test_association import fake_index


def test_partial_path_partitions_and_marginal_counts_by_enumeration():
    rng = np.random.default_rng(440)
    for size in [1, 2, 4]:
        edges = rng.normal(size=(size - 1, 3, 3))
        state = rng.normal(size=(size, 2, 3))
        mask = rng.uniform(size=state.shape) > 0.3
        mask[:, :, 0] = True
        z, n, e = marginalize(state, edges, mask)
        single = np.zeros_like(n)
        pair = np.zeros_like(e)
        total = 0.0
        for q in range(2):
            scores = {}
            for path in product(range(3), repeat=size):
                if not all(mask[t, q, j] for t, j in enumerate(path)):
                    continue
                scores[path] = sum(state[t, q, j] for t, j in enumerate(path)) + sum(
                    edges[t, j, path[t + 1]] for t, j in enumerate(path[:-1])
                )
            norm = logsumexp(list(scores.values()))
            total += norm
            for path, w in scores.items():
                p = np.exp(w - norm)
                for t, j in enumerate(path):
                    single[t, q, j] += p
                    if t:
                        pair[t - 1, path[t - 1], j] += p
        assert z == pytest.approx(total)
        np.testing.assert_allclose(n, single, atol=1e-12)
        np.testing.assert_allclose(e, pair, atol=1e-12)


def test_sequence_gradient_and_multi_view_target_mask():
    rng = np.random.default_rng(113)
    fields = rng.normal(size=(5, 3, 4))
    edges = rng.normal(size=(3, 4, 4, 3))
    valid = np.ones((4, 3, 4), bool)
    target = valid.copy()
    target[0, 0, 2:] = False
    target[1, 1, :2] = False
    target[2, 2, 1:] = False
    graph = TrainingGraph(
        ("a", "b", "c", "d"),
        ("u", "v", "w"),
        fields,
        edges,
        np.array([0, 1, 1, 2, 3]),
        np.array([2, 2, 3, 2, 3]),
        valid,
        target,
    )
    theta = rng.normal(size=7)
    value, gradient = graph.loss(theta)
    assert value >= 0
    numeric = approx_fprime(theta, lambda v: graph.loss(v)[0], 1e-7)
    np.testing.assert_allclose(gradient, numeric, rtol=2e-5, atol=2e-6)


def test_hidden_camera_belief_is_not_a_measured_location():
    x, seed = fake_index()
    probe = Probe(seed, 4)
    camera = np.full((10, 8, 8), 0.5)
    topo = Topology(camera, np.full((10, 8, 8, 36, 36), 0.5), camera)
    raw = x.query(probe)
    for memory in [True, False]:
        h = 8 if memory else 1
        states = allowed(x, [probe], h)
        assert states[seed.t, 0].sum() == 1
        assert states[seed.t, 0, seed.c if memory else 0]
        names, edges = transitions(x, topo, memory=memory)
        assert edges.shape == (3, 2 + h, 2 + h, len(names))
        model = Parameters(dict.fromkeys(observations(raw), 0.0), dict.fromkeys(names, 0.0), memory)
        scores = model.scores(x, raw, model.moves(x, topo), probe)
        assert scores.shape == x.obs.shape
        assert not scores[seed.t].any()
        assert not scores[1].any()
        np.testing.assert_allclose(scores[2], 1 / (h + 2))
        assert (scores.sum(axis=1) <= 1).all()


def test_bad_masks_cannot_create_a_phantom_path():
    with pytest.raises(ValueError):
        marginalize(np.ones((1, 2, 2)), np.ones((0, 2, 2)), np.zeros((1, 2, 2), bool))
