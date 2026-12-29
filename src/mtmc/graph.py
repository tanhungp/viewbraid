"""Time-directed detection edges. No test identity features or oracle track grouping."""

from functools import lru_cache

import numpy as np

from .ann import Z, annotations
from .chain import diverse, marginals
from .scene import Obs

L = 9
doors = [("O", "L2"), ("L2", "L3"), ("H", "L1"), ("H", "L2"), ("H", "L3")]
zones = sorted(set(Z.values()))
G = np.array(
    [
        [0 if u == v else 1 if (u, v) in doors or (v, u) in doors else 99 for v in zones]
        for u in zones
    ]
)
for k in range(len(G)):
    G = np.minimum(G, G[:, k, None] + G[k])
zi = [0] + [zones.index(Z[c]) for c in range(1, 8)]
DIST = G[zi][:, zi]


def center(b):
    return (b[..., :2] + b[..., 2:]) / np.array([2160.0, 1440.0], dtype="f")


def grid(x):
    v = (x * 6).astype(int).clip(0, 5)
    return v[..., 0] * 6 + v[..., 1]


@lru_cache(None)
def route_table(training, cams):
    # Estimate soft entry/exit modes using other recordings only.
    gridxy = (np.indices((6, 6)).reshape(2, -1).T + 0.5) / 6
    table = np.zeros((8, 8, L, 36, 36), "f")
    ct = np.zeros((8, 8, L), "f")
    for s in training:
        grouped: dict[int, dict[int, list[tuple[int, np.ndarray]]]] = {}
        for c in cams:
            for t, items in annotations(s, c).items():
                if (t - 1) % 30:
                    continue
                for p, *b in items:
                    grouped.setdefault(p, {}).setdefault(t, []).append((c, center(np.array(b))))
        for seen in grouped.values():
            times = sorted(seen)
            for t, u in zip(times, times[1:]):
                dt = (u - t) // 30
                if dt > L + 2:
                    continue
                for i, x in seen[t]:
                    for j, y in seen[u]:
                        if i == j:
                            continue
                        # Ignore continuous joint visibility for estimating doorway transitions.
                        if any(c == j for c, _ in seen[t]) and any(c == i for c, _ in seen[u]):
                            continue
                        w = np.exp(-0.5 * ((np.arange(1, L + 1) - dt) / (1 + 0.18 * dt)) ** 2) / (
                            len(seen[t]) * len(seen[u])
                        )

                        def kernel(pt):
                            return np.exp(-0.5 * np.sum(((gridxy - pt) / 0.15) ** 2, axis=1))

                        ct[i, j] += w
                        table[i, j] += (
                            w[:, None, None] * kernel(x)[None, :, None] * kernel(y)[None, None, :]
                        )
    out = 1.6 * np.tanh(np.log((table + 0.45) / (0.09 * ct[..., None, None] + 0.65)) * 0.62)
    return out


def pair(a, b, d, tbl):
    # inputs (times, candidates). Result is ordered earlier to later.
    i = a.cam[:, :, None]
    j = b.cam[:, None, :]
    same = i == j
    x = center(a.box)
    y = center(b.box)
    dist = np.sqrt(((x[:, :, None, :] - y[:, None, :, :]) ** 2).sum(-1))
    cos = a.feat @ b.feat.transpose(0, 2, 1)
    # Prefer physical continuity for adjacent frames, leave a finite restart score for every route.
    app = np.clip((cos - 0.31) * 5.0, -1.5, 1.6)
    close = 1.45 - 2.65 * np.minimum(1.0, dist / (0.52 + 0.08 * (d - 1)))
    within = (app + close) * np.exp(-0.38 * (d - 1))
    generic = (app * 0.62 - 0.5) * np.exp(-0.22 * (d - 1))
    penalty = (np.maximum(DIST[i, j] - 1, 0) * 1.7 + 0.35) * np.exp(-0.23 * (d - 1))
    area = tbl[i, j, d - 1, grid(x)[:, :, None], grid(y)[:, None, :]]
    cross = generic - penalty + area * 0.86
    if d <= 2:
        cross = cross - 0.35 * (DIST[i, j] > 0)
    return np.stack([np.where(same, within, generic), np.where(same, within, cross)]).astype("f")


def click(seed, n):
    return Obs(
        np.full((n, 1), seed.c),
        np.tile(seed.box.astype("f"), (n, 1, 1)),
        np.ones((n, 1)),
        np.tile(seed.feat, (n, 1, 1)),
        np.tile(seed.col, (n, 1, 1)),
    )


class Graph:
    def __init__(self, o, cams, training=("000",), table=None):
        self.o = o
        self.cams = tuple(cams)
        self.tbl = route_table(tuple(training), tuple(cams)) if table is None else table
        n, m = o.shape
        self.edges = np.zeros((2, n, L, m, m), "f")
        for d in range(1, min(n, L + 1)):
            self.edges[:, d:, d - 1] = pair(
                o.slice(slice(None, -d)), o.slice(slice(d, None)), d, self.tbl
            )

    def half(self, a, sign, variant=1):
        start = a.t
        ts = np.arange(start + sign, self.o.shape[0] if sign == 1 else -1, sign)
        n = len(ts)
        m = self.o.shape[1]
        if sign == 1:
            e = self.edges[variant, start + 1 :]
        else:
            e = np.zeros((n, L, m, m), "f")
            for d in range(1, min(n, L + 1)):
                e[d:, d - 1] = self.edges[variant, ts[:-d], d - 1].transpose(0, 2, 1)
        seed = click(a, 1)
        origin = np.zeros((min(L, n), m))
        for r, t in enumerate(ts[:L]):
            ob = self.o.slice(slice(t, t + 1))
            if sign == 1:
                origin[r] = pair(seed, ob, r + 1, self.tbl)[variant, 0, 0, :]
            else:
                origin[r] = pair(ob, seed, r + 1, self.tbl)[variant, 0, :, 0]
        return ts, e, origin


def posterior(graph, anchor, U, variant=1, paths=False):
    n, m = U.shape
    live = np.zeros((n, m))
    sm = live.copy()
    pp = np.full((5, n), -1, int)
    for direction in [1, -1]:
        ts, e, init = graph.half(anchor, direction, variant)
        if not len(ts):
            continue
        live[ts], sm[ts] = marginals(U[ts], e, init)
        if paths:
            pp[:, ts] = diverse(U[ts], e, init)
    return live, sm, pp
