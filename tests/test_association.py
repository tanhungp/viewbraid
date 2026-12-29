from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from benchmarks.topology import training_counts
from benchmarks.train import Dataset, fit_base
from mtmc.appearance import Attachment, Features, Probe, lead, matrix
from mtmc.association import Estimator, association_fields, external_similarity
from mtmc.links import Links, nearby, reciprocal
from mtmc.model_io import export
from mtmc.scene import Obs, Seed, norm
from mtmc.topology import SHAPE, Topology


def fake_index():
    rng = np.random.default_rng(377)
    cam = np.asarray([[1, 1], [0, 0], [1, 2], [2, 0]])
    box = np.broadcast_to(np.array([10, 5, 30, 65], dtype="f"), (*cam.shape, 4)).copy()
    box[0, 1] += [30, 0, 30, 0]
    f = norm(rng.normal(size=(*cam.shape, 256)).astype("f"))
    obs = Obs(cam, box, np.where(cam > 0, 0.9, 0), f, f.copy())
    tracks = np.asarray([[11, 21], [-1, -1], [11, 12], [12, -1]])
    motion = SimpleNamespace(token=tracks, confidence=obs.conf)
    rows = np.asarray([[0, 1, 40, 5, 60, 65], [1, 1, 10, 5, 30, 65], [1, 1, 10, 5, 30, 65]])
    attach = Attachment({1: rows}, {1: np.array([21, 11, 21])})
    x = Features(obs, motion, attach)
    seed = Seed(0, 1, box[0, 0], f[0, 0], f[0, 0])
    return x, seed


def test_nearest_sample_keeps_unattached_or_ambiguous_clicks():
    x, seed = fake_index()
    f = x.query(Probe(seed, 4))
    np.testing.assert_allclose(f["track_support"], [0.5, 0.5, 0.5, 0, 0])
    np.testing.assert_allclose(f["attachment"], 1)
    np.testing.assert_allclose(x.query(Probe(seed, 2))["track_support"], 0)
    assert x.query(Probe(seed, 3))["track_support"][0] == 0.5
    with pytest.raises(ValueError):
        Probe(seed, 16)
    with pytest.raises(ValueError):
        Probe(seed, 0)


def test_sparse_neighbours_and_reciprocal_choices():
    t = np.array([0, 1, 1, 1, 20])
    cams = np.array([1, 2, 2, 3, 3])
    a, b = nearby(t)
    assert list(zip(a, b, strict=True)) == [
        (i, j) for i, j in combinations(range(len(t)), 2) if t[j] - t[i] <= 9
    ]
    w = reciprocal(a, b, t, cams, np.zeros(len(a))).toarray()
    # Two competing nominations in camera 2 and an independent camera 3.
    np.testing.assert_allclose(w[0], [0, np.sqrt(1 / 6), np.sqrt(1 / 6), 0.5, 0])
    np.testing.assert_allclose(w, w.T)
    assert (w[-1] == 0).all()
    np.testing.assert_array_equal(lead(np.array([2, 4, 4, 1, -1]), t), [0, 0, 0, -3, 0])
    with pytest.raises(ValueError):
        nearby(np.array([2, 1]))


def test_gallery_does_not_reinforce_its_own_track():
    vec = np.array([[1.0, 0], [0, 1], [1, 0]])
    group = np.array([0, 0, 1])
    np.testing.assert_allclose(external_similarity(vec, group, np.ones(3)), [1, 0, np.sqrt(0.5)])
    np.testing.assert_allclose(external_similarity(vec, np.zeros(3, int), np.ones(3)), 0)
    np.testing.assert_allclose(external_similarity(vec, group, np.zeros(3)), 0)


def test_empty_topology_is_neutral_and_validates(tmp_path):
    n = np.zeros(SHAPE, np.int32)
    route = Topology.estimate(n, n)
    assert np.all(route.spatial == 0.5)
    x, _ = fake_index()
    i, j = nearby(x.time)
    delta = route.adjustment(i, j, x.time[j] - x.time[i], x.cam, x.box)
    np.testing.assert_allclose(delta, 0)
    n[2, 1, 2, 0, 0, 0, 0] = 100
    m = n.copy()
    m[2, 1, 2, 5, 5, 5, 5] = 100
    route = Topology.estimate(n, m)
    assert route.spatial[2, 1, 2, 0, 0] > route.spatial[2, 1, 2, 35, 35]
    route.save(tmp_path / "location.npz")
    loaded = Topology.load(tmp_path / "location.npz")
    np.testing.assert_array_equal(route.spatial, loaded.spatial)
    with pytest.raises(ValueError):
        Topology.estimate(m, n)


class Neutral:
    def logits(self, fields):
        return np.zeros(len(fields["lag"]))


def test_graph_uses_only_observed_nodes_and_allows_isolation():
    x, seed = fake_index()
    graph = Links.build(x, Neutral(), None, horizon=0)
    assert graph.after.nnz == graph.before.nnz == 0
    assert graph.simultaneous.nnz == 4
    assert graph.support[-1] == 0
    base = x.query(Probe(seed, 4))
    values = association_fields(x, base, np.ones(len(x.time)), graph)
    assert np.isfinite(matrix(values)).all()
    scores = x.expand(values["walk_1"])
    assert (scores[1] < 0).all()
    assert scores[3, 0] == 0
    assert scores[2, 1] > 0


def test_numeric_export_preserves_trees_and_schema(tmp_path):
    x = np.random.default_rng(2).normal(size=(500, 3)).astype("f")
    path = tmp_path / "tree.npz"
    columns = ("first", "second", "third")
    data = dict(zip(columns, x.T, strict=True))
    with threadpool_limits(limits=1):
        model = HistGradientBoostingClassifier(max_iter=10).fit(x, x[:, 0] > x[:, 2])
        export(model, path, x, schema=columns)
        replay = Estimator.load(path)
        np.testing.assert_allclose(replay.score(data), model.predict_proba(x)[:, 1])
    with pytest.raises(ValueError):
        replay.score({"renamed": x[:, 0], "second": x[:, 1], "third": x[:, 2]})


def test_fit_stops_before_opening_non_training_recordings():
    for s in ("020", "024", "001", "006"):
        with pytest.raises(ValueError):
            training_counts(s)
        with pytest.raises(ValueError):
            Dataset.read(s, "seven", vision=False)
        with pytest.raises(ValueError):
            fit_base(("004", s), [])


def test_filtering_uses_no_future_measurements_even_if_slot_count_changes():
    from mtmc.filtering import forward_scores
    from mtmc.graph import Graph, L
    from mtmc.model_io import MODELS, FrozenTrees

    rng = np.random.default_rng(307)
    table = np.zeros((8, 8, L, 36, 36), "f")
    model = FrozenTrees(MODELS / "appearance.npz")
    cams = np.array([[1, 0], [1, 0], [0, 0], [2, 0], [1, 0], [2, 1], [1, 2], [0, 0]])
    box = np.broadcast_to(np.array([25, 35, 180, 440], "f"), (*cams.shape, 4)).copy()
    feat = norm(rng.normal(size=(*cams.shape, 256)).astype("f"))
    obs = Obs(cams, box, np.where(cams > 0, 0.9, 0.0), feat, feat.copy())
    seed = Seed(0, 1, box[0, 0], feat[0, 0], feat[0, 0])
    full = forward_scores(Graph(obs, (1, 2), table=table), seed, model, smooth=True)
    for end in range(1, len(cams) + 1):
        width = max(1, int(obs.good[:end].sum(axis=1).max()))
        prefix = obs.slice((slice(None, end), slice(None, width)))
        part = forward_scores(Graph(prefix, (1, 2), table=table), seed, model)
        np.testing.assert_allclose(
            part["filter"], full["filter"][:end, :width], rtol=1e-6, atol=1e-7
        )
        assert "smoother" not in part
    assert (full["filter"][0] < 0).all()
    assert (full["filter"][2] == 0).all()
