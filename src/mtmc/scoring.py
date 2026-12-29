"""Retrospective inference. No labels or subject identifiers enter this module."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier

from .fusion import Motion
from .graph import Graph, posterior
from .learn import augment, predicted, scale, second_pass
from .manual import attach
from .scene import Obs, Seed, norm

# These columns can be computed for a new person from detections and one selection.
COLUMNS = (
    "cosine",
    "colour",
    "pooled_cosine",
    "pooled_colour",
    "raw_match",
    "pooled_match",
    "prior",
    "gallery5",
    "gallery10",
    "consensus",
    "original10",
    "original5",
    "rate_disagreement",
    "refresh_change",
    "neighbour_score",
    "neighbour_app",
    "link_support",
    "crop_quality",
    "detector",
    "relative_height",
    "same_camera",
    "near_seed",
    "cosine_lead",
    "pooled_lead",
    "consensus_lead",
    "posterior_lead",
    "anchor_support",
)
METHODS = ("cosine", "prior", "gallery5", "gallery10", "consensus", "reranked")
BASE = "gallery10"
FINAL = "reranked"


def lead(x, mask):
    """Advantage over the best alternative detection on this timestamp."""
    valid = np.where(mask, x, -1.0)
    if x.shape[1] < 2:
        return x
    first = valid.max(axis=1, keepdims=True)
    second = np.partition(valid, -2, axis=1)[:, -2:-1]
    return x - np.where(valid == first, second, first).clip(min=0)


def stack_evidence(p10, p5, prior, raw, pooled):
    """Round 1. Keep a route-independent path back to the original appearance."""
    return 0.38 * p10 + 0.23 * p5 + 0.16 * prior + 0.13 * raw + 0.10 * pooled


@dataclass
class Evidence:
    """Float score matrices have shape [report second, candidate slot]."""

    tensor: np.ndarray
    active: np.ndarray

    def __getitem__(self, name):
        return self.tensor[:, :, COLUMNS.index(name)]

    def rank(self, model):
        """Round 2. Candidate re-ranking with a fixed consensus residual."""
        x = self.tensor[self.active]
        out = {name: self[name].copy() for name in METHODS[:-1]}
        score = np.zeros(self.active.shape, dtype=float)
        if x.size:
            score[self.active] = model.predict_proba(x)[:, 1]
        out[FINAL] = 0.85 * score + 0.15 * self["consensus"]
        return {k: np.where(self.active, v, -1.0e6) for k, v in out.items()}


def reranker():
    # No raw descriptors, absolute times, participant numbers or camera IDs.
    return HistGradientBoostingClassifier(
        max_iter=72,
        max_leaf_nodes=9,
        learning_rate=0.085,
        l2_regularization=12.0,
        min_samples_leaf=180,
        early_stopping=False,
        random_state=754,
    )


class Search:
    """Static video index and feature extraction for a single site configuration."""

    def __init__(self, recording, cameras, o: Obs, appearance, route=None):
        self.recording = recording
        self.o = o
        self.appearance = appearance
        self.graph = Graph(o, cameras, ("000", "004"), table=route)
        self.at5 = Motion(recording, cameras, o, 5)
        self.at10 = Motion(recording, cameras, o, 10)
        self.pooled_features = self._pool(o.feat)
        self.pooled_colour = self._pool(o.col)

    def _pool(self, f):
        # Local frames only, down-weight weak or inconsistent support.
        near = self.at10.neighbours @ f.reshape(-1, f.shape[-1])
        w = 0.53 * self.at10.trust[:, :, None]
        return norm((1 - w) * f + w * near.reshape(f.shape)).astype("f")

    def _around(self, x):
        average = (self.at10.neighbours @ np.where(self.o.good, x, 0.0).ravel()).reshape(
            self.o.shape
        )
        return self.at10.trust * average + (1 - self.at10.trust) * x

    def prior(self, a):
        """Original 1 Hz topology model including its appearance refresh pass."""
        o = self.o
        sim = augment(o, a, [1, -1] if a.t else [1])
        logits = predicted(self.appearance, o, a, sim)
        unary = scale(logits, 2.5)
        sm = posterior(self.graph, a, unary)[1]
        extra = second_pass(o, a, sim, logits, sm)
        return posterior(self.graph, a, unary + 7.5 * (extra - sim))[1]

    def evidence(self, seed: Seed, frame=None):
        """Use an exact arbitrary-frame crop with a time-rounded reporting index."""
        o = self.o
        if not 0 <= seed.t < o.shape[0]:
            raise ValueError("Seed outside recording")
        if frame is not None and (frame - 1 + 15) // 30 != seed.t:
            raise ValueError("Seed frame does not match report time")

        def timed(model):
            if frame is None or (frame - 1) % 30 == 0:
                return seed
            return attach(seed, frame, self.recording, model)

        a5, a10 = timed(self.at5), timed(self.at10)
        first5, p5, _ = self.at5.run(self.graph, self.appearance, a5, "multi")
        first10, p10, _ = self.at10.run(self.graph, self.appearance, a10, "multi")
        prior = self.prior(seed)
        raw = o.feat @ seed.feat
        col = o.col @ seed.col
        sim = self.pooled_features @ seed.feat
        colour = self.pooled_colour @ seed.col
        app = expit(predicted(self.appearance, o, seed))
        pooled = expit(predicted(self.appearance, o, seed, 0.55 * sim + 0.45 * raw))
        combined = stack_evidence(p10, p5, prior, app, pooled)
        height = np.maximum(1, o.box[:, :, 3] - o.box[:, :, 1])
        seed_height = max(1, seed.box[3] - seed.box[1])
        age = np.exp(-abs(np.arange(len(raw)) - seed.t) / 6)
        token = self.at10.anchor(a10)
        attached = (
            np.zeros_like(raw) if token is None else (self.at10.token == token) * age[:, None]
        )
        f = np.stack(
            [
                raw,
                col,
                sim,
                colour,
                app,
                pooled,
                prior,
                p5,
                p10,
                combined,
                first10,
                first5,
                abs(p10 - p5),
                p10 - first10,
                self._around(combined),
                self._around(app),
                self.at10.trust,
                self.at10.quality,
                o.conf,
                np.log(height / seed_height),
                o.cam == seed.c,
                np.broadcast_to(age[:, None], raw.shape),
                lead(raw, o.good),
                lead(sim, o.good),
                lead(combined, o.good),
                lead(p10, o.good),
                attached,
            ],
            axis=-1,
        )
        assert f.shape == (*o.shape, len(COLUMNS)) and np.isfinite(f).all()
        active = o.good.copy()
        active[seed.t] = False
        return Evidence(f, active)


def top(scores, mask, k=5):
    """Stable order; use -1 for missing slots, including the selected instant."""
    x = np.where(mask, scores, -1.0e6)
    ix = np.argsort(-x, axis=1, kind="stable")[:, :k]
    return np.where(np.take_along_axis(mask, ix, axis=1), ix, -1), x.max(1)


def propose_review(scores, valid, t):
    """Request one decision when strong candidates disagree, well away from the click."""
    ix, q = top(scores[FINAL], valid)
    if ix.shape[1] < 2:
        return None
    slots = np.arange(len(q))
    competitor = scores[FINAL][slots, ix[:, 1]]
    a = top(scores[BASE], valid)[0][:, 0]
    b = top(scores["cosine"], valid)[0][:, 0]
    eligible = (abs(slots - t) >= 20) & (ix[:, 1] >= 0) & (q >= 0.18)
    utility = (
        0.45 * (1 - np.abs(q - 0.60))
        + 0.25 * np.clip(competitor, 0, 1)
        + 0.16 * (a != ix[:, 0])
        + 0.14 * (b != ix[:, 0])
    )
    return int(np.argmax(np.where(eligible, utility, -1))) if eligible.any() else None


def include_review(original, confirmed, selected, valid):
    """A confirmed second crop can add support. Neither crop is discarded."""
    if confirmed is None:
        return original.copy()
    valid = valid.copy()
    valid[selected] = False
    a, b = np.clip(original, 0, 1), np.clip(confirmed, 0, 1)
    # Strong views retain most of their evidence if the other angle is poor.
    pooled = 0.46 * a + 0.24 * b + 0.30 * np.maximum(a, b)
    return np.where(valid, pooled, -1.0e6)


def rescore_confirmed(index, model, scores, active, t, j):
    """One explicit positive correction. Never choose the correction by score alone."""
    if not (0 <= t < active.shape[0] and 0 <= j < active.shape[1] and active[t, j]):
        raise ValueError("Invalid review target")
    choices = top(scores[FINAL], active)[0][t]
    if j not in choices:
        raise ValueError("The box was not offered for review")
    o = index.o
    selection = Seed(t, int(o.cam[t, j]), o.box[t, j], o.feat[t, j], o.col[t, j])
    second = index.evidence(selection).rank(model)[FINAL]
    return include_review(scores[FINAL], second, t, active)
