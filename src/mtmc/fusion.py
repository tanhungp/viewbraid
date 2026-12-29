"""Local track evidence for one-click retrospective search.
Input: measured detections, integer-time embeddings and frozen seed. No evaluation identities.
"""

from collections import defaultdict

import numpy as np
from scipy.sparse import csr_matrix

from .download import R
from .graph import posterior
from .learn import predicted, scale, second_pass
from .scene import iou, norm
from .tracks import cache


class Motion:
    """Collect a track's one-second detections."""

    def __init__(self, s, cams, o, hz, kind="kf"):
        self.o = o
        self.hz = hz
        self.token = np.full(o.shape, -1, np.int64)
        self.confidence = np.zeros(o.shape)
        self.samples = defaultdict(list)
        for c in cams:
            with np.load(R / f"{s}_{c}.obs.npz") as f:
                ds = f["dense"]
            tr = cache(s, c, hz, kind)
            ids = tr["ids"]
            chosen = (ds[:, 1] >= 0.35) & (ds[:, 0] % 10 == 0) & (ds[:, 0] < 10 * o.shape[0])
            ii, jj = np.where(o.cam == c)
            np.testing.assert_allclose(ds[chosen, 2:6], o.box[ii, jj])
            assert np.all(ids[chosen] >= 0)
            self.token[ii, jj] = ids[chosen] * 10 + c
            points = defaultdict(list)
            for n in np.flatnonzero((ids >= 0) & (ds[:, 0] < 10 * o.shape[0])):
                points[ids[n] * 10 + c].append(n)
            lookup = {n: (int(t), int(j)) for n, t, j in zip(np.flatnonzero(chosen), ii, jj)}
            for track, ix in points.items():
                ixs = np.asarray(ix)
                ticks = ds[ixs, 0].astype(int)
                for b, n in enumerate(ix):
                    if n not in lookup:
                        continue
                    t, j = lookup[n]
                    # Reduce certainty of a connection after crowded, ambiguous or weak steps.
                    recent = (ticks > ticks[b] - 10) & (ticks <= ticks[b]) & (ticks > ticks[0])
                    rel = float(np.min(tr["link"][ixs[recent]], initial=0.65))
                    self.confidence[t, j] = rel
                    self.samples[track].append((t, j))
        self.quality = self.compute_quality()
        self.neighbours, self.trust = self.pooling()

    def compute_quality(self):
        o = self.o
        b = o.box
        h = b[:, :, 3] - b[:, :, 1]
        border = (b[:, :, 0] < 4) | (b[:, :, 1] < 4) | (b[:, :, 2] > 1076) | (b[:, :, 3] > 716)
        width = (b[:, :, 2] - b[:, :, 0]) / np.maximum(h, 1)
        # Intersection over the candidate's area, with other boxes in the same view.
        low = np.maximum(b[:, :, None, :2], b[:, None, :, :2])
        high = np.minimum(b[:, :, None, 2:], b[:, None, :, 2:])
        ratio = (high - low).clip(min=0).prod(-1) / np.maximum(
            1, (b[:, :, 2:] - b[:, :, :2]).prod(-1)
        )[:, :, None]
        ratio *= (o.cam[:, :, None] == o.cam[:, None, :]) & ~np.eye(b.shape[1], dtype=bool)
        return (
            (0.1 + 0.9 * o.conf**1.5)
            * np.clip(h / 205.0, 0.22, 1.25)
            * np.where(border, 0.35, 1)
            * np.clip(1 - 0.8 * ratio.max(-1), 0.15, 1)
            * np.where((width < 0.19) | (width > 0.82), 0.5, 1)
        ) * o.good

    def pooling(self):
        n, m = self.o.shape
        rows = []
        cols = []
        weights = []
        for points in self.samples.values():
            for r, (t, j) in enumerate(points):
                for k in range(max(0, r - 4), min(r + 5, len(points))):
                    u, v = points[k]
                    if k == r or abs(u - t) > 4:
                        continue
                    edges = points[min(k, r) + 1 : max(k, r) + 1]
                    link = min(self.confidence[z] for z in edges)
                    weight = np.exp(-0.40 * (abs(u - t) - 1)) * link * (0.30 + self.quality[u, v])
                    rows.append(t * m + j)
                    cols.append(u * m + v)
                    weights.append(weight)
        mat = csr_matrix((weights, (rows, cols)), shape=(n * m, n * m))
        mass = np.asarray(mat.sum(1)).ravel()
        mat = mat.multiply(1 / np.maximum(mass[:, None], 1e-9)).tocsr()
        return mat, np.clip(mass.reshape(n, m) / 1.0, 0, 1)

    def anchor(self, a):
        if hasattr(a, "local_token"):
            return a.local_token if a.local_token >= 0 else None
        o = self.o
        ix = np.where(o.cam[a.t] == a.c)[0]
        if not len(ix):
            return None
        score = iou(a.box[None, :], o.box[a.t, ix])[0]
        if score.max() < 0.50:
            return None
        return self.token[a.t, ix[score.argmax()]]

    def reference(self, a, mode="mean", before=None):
        o = self.o
        token = self.anchor(a)
        base = o.feat @ a.feat
        extra = np.zeros(o.shape)
        if token is None:
            return base, extra
        pts = self.samples[token]
        # Keep the clicked crop immutable and gather a few close, stable views.
        chosen = []
        for t, j in pts:
            dt = abs(t - a.t)
            if dt < 1 or dt > 7:
                continue
            if before is not None and not a.t < t < before:
                continue
            rel = min(self.confidence[u, v] for u, v in pts if min(t, a.t) < u <= max(t, a.t))
            extra[t, j] = np.exp(-0.24 * (dt - 1)) * rel / 0.65
            if rel < 0.24 or base[t, j] < 0.14:
                continue
            quality = self.quality[t, j] if mode != "plain" else 1.0
            w = (
                quality
                * rel
                * np.exp(-0.125 * (dt - 1))
                * np.clip((base[t, j] + 0.1) * 1.9, 0.20, 1.0)
            )
            chosen.append((w, t, j))
        if not chosen:
            return base, extra
        chosen.sort(reverse=True)
        views = np.array([o.feat[t, j] for _, t, j in chosen])
        weights = np.array([w for w, _, _ in chosen])
        proto = norm(0.48 * a.feat + 0.52 * np.average(views, axis=0, weights=weights))
        sim = 0.35 * base + 0.65 * (o.feat @ proto)
        if mode == "multi":
            ids: list[int] = []
            heights: list[float] = []
            for k, (w, t, j) in enumerate(chosen):
                h = o.box[t, j, 3] - o.box[t, j, 1]
                if ids and (
                    w < 0.12 * weights[0]
                    or any(
                        (views[k] @ views[other] > 0.84 and abs(np.log(h / heights[u])) < 0.33)
                        for u, other in enumerate(ids)
                    )
                ):
                    continue
                ids.append(k)
                heights.append(h)
                if len(ids) >= 5:
                    break
            bank = views[ids]
            sizes = np.array(heights, float)
            ch = np.maximum(1.0, o.box[:, :, 3] - o.box[:, :, 1])
            # Modest preference for comparable resolutions, never a hard size gate.
            adjusted = (o.feat @ bank.T) - 0.034 * np.abs(np.log(ch[:, :, None] / sizes)).clip(
                max=2
            )
            adjusted -= 0.038 * (1 - weights[ids] / weights[0])
            sim = 0.72 * sim + 0.28 * (adjusted.max(2) - 0.022 * np.log(len(ids)))
        return sim, extra

    def smooth(self, logit):
        valid = self.o.good
        msg = (self.neighbours @ np.where(valid, np.clip(logit, -7, 6), 0).ravel()).reshape(
            valid.shape
        )
        return np.where(valid, (0.43 * self.trust) * np.clip(msg - logit, -4, 4), 0.0)

    def run(self, g, clf, a, mode="mean", reference=None):
        sim, support = self.reference(a, mode)
        if reference is not None:
            sim = reference
        logits = predicted(clf, self.o, a, sim)
        orig = scale(logits, 2.5)
        # A single high-confidence observation should help both neighbouring detections.
        unary = orig + self.smooth(logits) + 1.45 * support
        sm = posterior(g, a, unary)[1]
        bonus = second_pass(self.o, a, sim, logits, sm)
        refined = unary + 7.5 * (bonus - sim)
        scores = posterior(g, a, refined)[1]
        return sm, scores, refined
