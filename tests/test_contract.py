"""Offline checks. No dataset, network, model downloads or GUI required."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from mtmc.benchmark import threshold
from mtmc.evaluate import events, paired, stats
from mtmc.model_io import MODELS, FrozenTrees, export
from mtmc.routes import outcomes, paths
from mtmc.scene import Seed, match
from mtmc.scoring import BASE, FINAL, METHODS, Search, include_review, top
from mtmc.search import private_write, read_obs

from .test_chain import test as chain_test
from .test_motion import test as motion_test


class Contracts(unittest.TestCase):
    def test_brute_force(self):
        chain_test()

    def test_forecast_and_causality(self):
        motion_test()

    def test_roles(self):
        gt = np.array([[1, 1, 41, 91]])
        boxes = np.array([[1, 1, 41, 91], [1, 1, 39, 87]])
        np.testing.assert_array_equal(match(boxes, gt, np.array([6])), [6, -1])

    def test_missing_and_tied(self):
        x = np.array([[0.7, 0.7, 0.6], [0.9, 0.7, 0.2], [0.3, 0.2, 0.1]])
        valid = np.array([[1, 1, 1], [0, 0, 0], [0, 1, 0]], bool)
        ix, scores = top(x, valid)
        self.assertEqual(ix.tolist(), [[0, 1, 2], [-1] * 3, [1, -1, -1]])
        self.assertLess(scores[1], -1.0e5)
        np.testing.assert_array_equal(include_review(x, None, 2, valid), x)
        out = include_review(x, x, 0, valid)
        self.assertTrue(np.all(out[0] < -1.0e5))
        self.assertTrue(valid[0].all())
        self.assertAlmostEqual(out[2, 1], x[2, 1])

    def test_grouped(self):
        p = paired([(4, 10, 2, 3), (4, 10, 2, 3), (5, 30, 9, 12)])
        self.assertEqual(p["interval_pp"], [10.0, 10.0])
        self.assertEqual(p["keys"], 2)

    def test_cutoff_and_denominators(self):
        cfg = threshold(np.array([1, 99, 1]), np.array([0.7, 0.7, 0.5]), np.array([1, 0, 1]))
        self.assertEqual(cfg["balanced"], 0.5)
        self.assertEqual(cfg["strict"], 2)
        vis = np.array([1, 1, 0, 0, 1, 1], bool)
        act = np.array([1, 0, 1, 1, 1, 1], bool)
        rank = [1, 99, 99, 99, 3, 99]
        q = dict(
            truth=np.stack((act, vis, vis & np.array([1, 1, 0, 0, 1, 0], bool), np.zeros(6, bool))),
            meta=np.array([9, 31, 1, 4, 1]),
            m=np.array(
                [rank, [0.7, -1e6, 0.8, 0.1, 0.1, -1e6], [0, -1, 0, 1, 1, -1], [0, 0, 1, 0, 0, 0]]
            ),
        )
        d = stats([q], "m", cfg)
        self.assertEqual(
            [
                d[k]
                for k in (
                    "elapsed",
                    "visible",
                    "top1",
                    "top5",
                    "correct",
                    "wrong",
                    "blind_claims",
                    "possible",
                )
            ],
            [5, 3, 1, 2, 1, 1, 1, 2],
        )

    def test_directional_recovery(self):
        vis = np.ones(19, bool)
        vis[[5, 6, 11, 12]] = False
        act = np.arange(19) != 9
        q = dict(truth=[act, vis], meta=[1, 271, 9, 4, 1])
        q[BASE] = np.stack(
            [np.ones(19), np.ones(19), np.ones(19), np.isin(np.arange(19), [7, 8, 10])]
        )
        ev = list(events(q, 0.5))
        self.assertEqual(
            [(kind, int(ix[0])) for kind, ix in ev],
            [("return", 4), ("error", 7), ("return", 13), ("error", 11)],
        )

    def test_no_route_switching(self):
        r = np.array([[-1, 0, 0, 0, 0], [-1, 1, 1, 1, 1]])
        who = np.array([[0, 1], [1, 0], [1, 0], [0, 1], [0, 1]])
        outcome = outcomes(r, who, 1, np.arange(5) != 0, np.ones(5, bool), 2)
        self.assertEqual(outcome["best_visible"], 2)
        self.assertEqual(outcome["any_tick"], 4)
        self.assertEqual(outcome["every_second"], 0)

    def test_trees(self):
        x = np.random.default_rng(105).normal(size=(400, 7))
        y = x[:, 0] + x[:, 1] > 0.1
        clf = HistGradientBoostingClassifier(max_iter=12, random_state=73).fit(x, y)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.npz"
            export(clf, p, x)
            a = FrozenTrees(p)
            np.testing.assert_allclose(a.predict_proba(x), clf.predict_proba(x), atol=1e-8)
            with self.assertRaises(ValueError):
                a.predict_proba(x[:, :3])

    def test_private_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out.json"
            private_write(out, {"tick": 22})
            with self.assertRaises(FileExistsError):
                private_write(out, {})
            self.assertEqual(out.stat().st_mode & 0o077, 0)

    def test_end_to_end_without_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for c in [3, 6]:
                ds, rows, features = [], [], []
                for k in range(190):
                    people = []
                    if (k < 80 and c == 3) or (k >= 110 and c == 6):
                        people.append((1, 100 + k))
                    if c == 3 and not 80 <= k < 110:
                        people.append((2, 770 - k))
                    for p, x in people:
                        box = [x, 20, x + 64, 168 + k / 4]
                        j = -1
                        if k % 10 == 0:
                            j = len(rows)
                            rows.append([k // 10, 0.95, *box])
                            v = np.zeros(512)
                            v[p] = v[p + 256] = 1
                            features.append(v)
                        ds.append([k, 0.95, *box, j])
                np.savez(
                    root / f"A_{c}.obs.npz",
                    n=19,
                    frames=190,
                    hz=10,
                    dense=ds,
                    actual=rows,
                    dv=features,
                )
            o = read_obs("A", (3, 6), root)
            q = Seed(4, 3, o.box[4, 0], o.feat[4, 0].copy(), o.col[4, 0])

            class Toy:
                def decision_function(self, x):
                    return 8 * x[:, 0] - 3

                def predict_proba(self, x):
                    return np.column_stack([1 - x[:, 0], x[:, 0]])

            app = (
                FrozenTrees(MODELS / "appearance.npz")
                if (MODELS / "appearance.npz").exists()
                else Toy()
            )
            rk = (
                FrozenTrees(MODELS / "reranker.npz")
                if (MODELS / "reranker.npz").exists()
                else Toy()
            )
            with (
                patch("mtmc.fusion.R", root),
                patch("mtmc.tracks.R", root),
                patch("mtmc.manual.R", root),
            ):
                index = Search("A", (3, 6), o, app, route=np.zeros((8, 8, 9, 36, 36)))
                e = index.evidence(q, 123)
                scores = e.rank(rk)
                self.assertEqual(tuple(scores.keys()), METHODS)
                self.assertFalse(e.active[4].any())
                self.assertFalse(e.active[8:11].any())
                self.assertEqual(int(top(scores["cosine"], e.active)[0][18, 0]), 1)
                self.assertEqual(q.feat[1], 1)
                exact, diverse, z = paths(index, q, e.active, scores[FINAL], 0.5)
                for r in (exact, diverse):
                    self.assertEqual(r.shape, (5, 19))
                    self.assertTrue((r[:, [4, 8, 9, 10]] == -1).all())
                self.assertTrue((np.diff(z) <= 1e-6).all())
