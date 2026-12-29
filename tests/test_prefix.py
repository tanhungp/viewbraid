from types import SimpleNamespace

import numpy as np
import pytest

from mtmc.appearance import Attachment, Features, Probe, matrix
from mtmc.diffusion import Ranker, Settings
from mtmc.prefix import Prefix, by_time, directed_retrieval, running
from mtmc.scene import Obs, Seed, norm
from mtmc.topology import Topology


class Edge:
    """Use each edge column so an accidental lookahead in any feature is detectable."""

    def logits(self, fields):
        data = matrix(fields)
        return (data @ np.linspace(-0.05, 0.05, data.shape[1])).clip(-4, 4)


def sample(extra: bool):
    rng = np.random.default_rng(230)
    times, slots = 9, 5
    cams = np.zeros((times, slots), int)
    cams[:5, :3] = [1, 1, 3]
    cams[2] = 0
    cams[5:] = [1, 1, 3, 4, 4]
    box = np.broadcast_to(np.array([10, 5, 30, 65], dtype="f"), (*cams.shape, 4)).copy()
    box[:, :, ::2] += np.arange(slots)[None, :, None] * 15
    feat = norm(rng.normal(size=(*cams.shape, 64)).astype("f"))
    col = norm(rng.normal(size=(*cams.shape, 64)).astype("f"))
    token = np.broadcast_to([11, 21, 13, 4, 14], cams.shape)
    # A new camera with a lower token and strong matching vectors appears later.
    feat[5:] = feat[0, 0]
    col[5:] = col[0, 0]
    rows = np.array([[10, 1, 10, 5, 30, 65], [70, 1, 10, 5, 30, 65]])
    obs = Obs(cams, box, np.where(cams > 0, 0.85, 0), feat, col)
    if not extra:
        obs = obs.slice((slice(5), slice(3)))
        token = token[:5, :3]
        rows = rows[:1]
    attachment = Attachment({1: rows}, {1: np.full(len(rows), 11)})
    features = Features(obs, SimpleNamespace(token=token, confidence=obs.conf), attachment)
    probe = Probe(Seed(1, 1, box[1, 0], feat[1, 0], col[1, 0]), 31)
    return features, probe


def test_prefix_running_averages_and_simultaneity():
    a = np.arange(1, 6).reshape(-1, 1)
    sums, counts = running(a, np.array([2, 1, 1, 2, 2]))
    np.testing.assert_array_equal(sums[:, 0], [1, 2, 5, 5, 10])
    np.testing.assert_array_equal(counts, [1, 1, 2, 2, 3])
    np.testing.assert_array_equal(by_time(a, np.array([0, 0, 1, 3, 3]), 5)[:, 0], [3, 6, 6, 15, 15])


def test_future_ties_do_not_change_earlier_neighbors():
    x = np.ones((11, 1))
    ids = np.arange(len(x))
    time = ids // 2
    opts = Settings(3)
    g = directed_retrieval(x, ids, time, np.ones_like(ids), opts, batch=3).toarray()
    assert not g[time[:, None] < time].any()
    assert not g.diagonal().any()
    np.testing.assert_array_equal(np.flatnonzero(g[-1]), [0, 1, 2])
    early = directed_retrieval(x[:6], ids[:6], time[:6], np.ones(6), opts).toarray()
    np.testing.assert_array_equal(g[:6, :6], early)


@pytest.mark.parametrize("real", [False, True])
def test_whole_prefix_search_is_invariant_to_future_observations(real):
    camera = np.full((10, 8, 8), 0.2)
    topo = Topology(camera, np.full((10, 8, 8, 36, 36), 0.4), camera) if real else None
    x, p = sample(False)
    full, q = sample(True)
    a = Prefix.build(x, Edge(), topo, Settings(3))
    b = Prefix.build(full, Edge(), topo, Settings(3))
    n = len(x.time)
    np.testing.assert_allclose(a.temporal.toarray(), b.temporal[:n, :n].toarray(), atol=1e-12)
    short = a.fields(p)
    long = b.fields(q)
    for key in short:
        np.testing.assert_allclose(short[key], long[key][:n], atol=1e-10)
    model = Ranker(dict.fromkeys(short, 0.4), 1.0, 0.0)
    for key, scores in a.scores(p, model).items():
        assert np.all(scores[:2] == -1e6)
        np.testing.assert_allclose(scores, b.scores(q, model)[key][:5, :3], atol=1e-8)
