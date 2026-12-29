"""Pool a motion track softly when an intervening identity change is plausible."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from .appearance import Features, Probe, matrix
from .diffusion import Gallery, retrieval
from .links import edge_features
from .scene import norm


def adjacent(groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Consecutive observations of a token. Input is already in report order."""
    order = np.argsort(groups, kind="stable")
    take = groups[order[1:]] == groups[order[:-1]]
    return order[:-1][take], order[1:][take]


def covariates(x: Features) -> tuple[tuple[str, ...], np.ndarray]:
    i, j = adjacent(x.group)
    fields = edge_features(x, i, j)
    # A normalized pooled vector compared with itself is identically one.
    # Standardization would otherwise amplify float32 round-off into a predictor.
    for name in ("same_camera", "track", "intel_track", "colour_track"):
        del fields[name]
    return tuple(fields), matrix(fields).astype(float)


@dataclass(frozen=True)
class Continuation:
    names: list[str]
    weights: list[float]
    intercept: float
    constant: float

    def predict(self, x: Features) -> np.ndarray:
        names, values = covariates(x)
        if tuple(self.names) != names:
            raise ValueError("Fitted continuation features have changed")
        return expit(values @ np.asarray(self.weights) + self.intercept)


def expectation(values: np.ndarray, groups: np.ndarray, probability: np.ndarray) -> np.ndarray:
    """Expected sum in the segment around each node under independent break events.

    Each pair contributes its value times the product of intervening survival
    probabilities. Ordered edges within each track permit two triangular scans.
    No division by a path product is needed, even for zero probability links.
    """
    i, j = adjacent(groups)
    if (
        values.ndim != 2
        or len(values) != len(groups)
        or probability.shape != i.shape
        or not np.all((probability >= 0) & (probability <= 1))
    ):
        raise ValueError("Expected aligned rows and one probability per adjacent pair")
    forward = values.astype(float, copy=True)
    reverse = forward.copy()
    for k in range(len(i)):
        forward[j[k]] += probability[k] * forward[i[k]]
    for k in range(len(i) - 1, -1, -1):
        reverse[i[k]] += probability[k] * reverse[j[k]]
    return forward + reverse - values


@dataclass
class LocalGallery(Gallery):
    local: np.ndarray

    @classmethod
    def pool(cls, base: Gallery, probability: np.ndarray) -> "LocalGallery":
        x = base.x
        centered = norm(x.emb["intel"] - base.offset)
        local = norm(expectation(centered, x.group, probability)).astype("f")
        mixed = norm(centered + local)
        neighbors = retrieval(mixed, x.group, base.settings)
        return cls(x, base.settings, base.offset, base.tracks, mixed, neighbors, local)

    def anchor(self, probe: Probe) -> np.ndarray:
        x = self.x
        support = x.attachment.weights(probe.seed, probe.frame, x.tracks)
        vector = norm(probe.seed.feat - self.offset)
        for g in np.flatnonzero(support):
            rows = np.flatnonzero(x.group == g)
            lag = abs(x.time[rows] * 30 - (probe.frame - 1))
            vector = vector + support[g] * self.local[rows[lag == lag.min()]].mean(axis=0)
        return norm(vector)
