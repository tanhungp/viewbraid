"""Calibrators trained only on earlier sessions. Never pass test identities into these scorers."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .chain import NEG
from .graph import center
from .scene import norm


def features(o, a, sim=None):
    # All columns at a queried instant use only the initial box and this instant.
    b = o.box
    h = (b[..., 3] - b[..., 1]) / 720
    w = (b[..., 2] - b[..., 0]) / 1080
    border = (b[..., 0] < 4) | (b[..., 2] > 1076) | (b[..., 1] < 4) | (b[..., 3] > 716)
    ah = (a.box[3] - a.box[1]) / 720
    aw = (a.box[2] - a.box[0]) / 1080
    ab = (a.box[0] < 4) | (a.box[2] > 1076) | (a.box[1] < 4) | (a.box[3] > 716)
    raw = o.feat @ a.feat if sim is None else sim
    col = o.col @ a.col

    def diff(x):
        # Signed advantage over best different box this second.
        z = np.where(o.good, x, -1.0)
        if z.shape[1] == 1:
            return np.zeros_like(z)
        hi = z.max(1, keepdims=True)
        lo = np.partition(z, -2, axis=1)[:, -2:-1]
        return x - np.maximum(0.12, np.where(z == hi, lo, hi))

    C = o.cam == a.c

    def put(f):
        return np.broadcast_to(f, o.shape)

    return np.stack(
        [
            raw,
            col,
            diff(raw),
            diff(col),
            o.conf,
            h,
            w / np.maximum(h, 0.01),
            border,
            C,
            put(ah),
            put(aw / ah),
            put(ab),
            np.abs(np.log(np.maximum(h, 0.01) / ah)),
        ],
        axis=2,
    ).astype("f")


def classifier(X, Y):
    # Small trees and a fixed split with no internal validation leaking adjacent frames.
    clf = HistGradientBoostingClassifier(
        max_iter=85,
        learning_rate=0.085,
        l2_regularization=8.0,
        min_samples_leaf=120,
        max_leaf_nodes=11,
        random_state=87,
        early_stopping=False,
    )
    return clf.fit(np.concatenate(X), np.concatenate(Y))


def train(scenes):
    X = []
    Y = []
    for sc in scenes:
        o = sc.obs
        for p in sc.people:
            times = np.flatnonzero(sc.truth(p).any(1))
            for t in np.unique(np.rint(np.linspace(0, len(times) - 1, 12)).astype(int)):
                a = sc.anchor(p, int(times[t]))
                sel = o.good & (np.abs(np.arange(sc.T) - a.t)[:, None] > 2)
                X.append(features(o, a)[sel])
                Y.append((sc.who == p)[sel])
    return classifier(X, Y)


def predicted(clf, o, a, sim=None):
    z = np.full(o.shape, NEG)
    z[o.good] = clf.decision_function(features(o, a, sim)[o.good])
    return z


def scale(logits, offset=0.60, weight=1.0):
    return np.where(logits > NEG / 2, weight * np.clip(logits, -9, 7) - offset, NEG)


def local_views(o, a, sign):
    # Only grow a tiny local view set within the click camera. No global feedback.
    frames = [a.feat]
    last = a.feat
    x = center(a.box)
    for h in range(1, 6):
        t = a.t + sign * h
        if t < 0 or t >= len(o.cam):
            break
        v = o.feat[t]
        d = np.linalg.norm(center(o.box[t]) - x, axis=1)
        cos = v @ last
        joint = 0.55 * cos + 0.45 * (v @ a.feat) - 0.55 * d + 0.09 * (o.conf[t] - 0.7)
        score = np.where((o.cam[t] == a.c) & (d < 0.33) & (cos > 0.27), joint, -5.0)
        j = score.argmax()
        if score[j] < 0.29 or (len(v) > 1 and score[j] - np.partition(score, -2)[-2] < 0.06):
            break
        last = v[j]
        x = center(o.box[t, j])
        frames.append(last)
    return frames[1:]


def augment(o, a, directions):
    # Retrospective version. Average a few trusted views before searching in either direction.
    views = [f for sign in directions for f in local_views(o, a, sign)]
    if not views:
        return o.feat @ a.feat
    proto = norm(0.50 * a.feat + 0.50 * np.mean(views, axis=0))
    return 0.65 * (o.feat @ proto) + 0.35 * (o.feat @ a.feat)


def second_pass(o, a, sim, frame, sm):
    """One conservative re-query pass. Require support in multiple independent time bins.
    Avoid giving a sample credit for contributing to its own gallery."""
    n, m = o.shape
    i = np.arange(n)
    j = sm.argmax(1)
    valid = (
        (sm[i, j] > 0.78)
        & (frame[i, j] > 0.25)
        & (sim[i, j] > 0.32)
        & (o.conf[i, j] > 0.65)
        & (abs(i - a.t) > 4)
    )
    ids: list[int] = []
    for t in np.flatnonzero(valid)[np.argsort(-sm[valid].max(1), kind="stable")]:
        if all(abs(t - s) >= 4 for s in ids):
            ids.append(t)
        if len(ids) == 25:
            break
    if len(ids) < 3:
        return sim
    indices = np.array(ids)
    votes = o.feat[indices, j[indices]]
    far = (abs(i[:, None] - indices[None, :]) > 4).astype("f")
    proto = norm(far @ votes)
    extra = np.einsum("tmd,td->tm", o.feat, proto)
    return np.where(far.sum(1)[:, None] >= 3, extra, sim)
