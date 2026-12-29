"""Learned edges and simultaneous-view support for retrospective association."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy.sparse import csr_matrix

from .appearance import Columns, Features, dot, lead
from .graph import DIST, L
from .topology import Topology


class Predictor(Protocol):
    def logits(self, fields: Columns) -> np.ndarray: ...


def nearby(seconds: np.ndarray, horizon: int = L) -> tuple[np.ndarray, np.ndarray]:
    """Each unordered pair once, including simultaneous views. Sorted by time."""
    if seconds.size == 0 or (np.diff(seconds) < 0).any():
        raise ValueError("Expected a nonempty chronological node list")
    end = np.searchsorted(seconds, seconds + horizon, side="right")
    n = end - np.arange(len(seconds)) - 1
    i = np.repeat(np.arange(len(n)), n)
    j = i + 1 + np.arange(len(i)) - np.repeat(n.cumsum() - n, n)
    return i, j


def similarity(x: np.ndarray, i: np.ndarray, j: np.ndarray, *, batch: int = 4096) -> np.ndarray:
    """Pairwise inner products with memory bounded by two short feature slices."""
    out = np.empty(len(i), dtype="f")
    for start in range(0, len(i), batch):
        k = slice(start, start + batch)
        out[k] = dot(x[i[k]], x[j[k]])
    return out


@dataclass
class History:
    """Per-node appearance statistics including only data available at that report."""

    centered: Columns
    pooled: Columns
    coherence: np.ndarray


def edge_features(
    x: Features, i: np.ndarray, j: np.ndarray, *, history: History | None = None
) -> Columns:
    lag = x.time[j] - x.time[i]
    same = x.cam[i] == x.cam[j]
    height = np.sqrt(x.height[i] * x.height[j])
    displacement = np.linalg.norm(x.center[i] - x.center[j], axis=1) / height
    ratio = np.abs(np.log(x.height[i] / x.height[j]))
    consistency = x.static["coherence"] if history is None else history.coherence
    fields = {
        "lag": lag,
        "same_camera": same,
        "track": x.token[i] == x.token[j],
        "displacement": np.where(same, displacement, 0),
        "scale": np.where(same, ratio, 0),
        "min_conf": np.minimum(x.conf[i], x.conf[j]),
        "min_height": np.minimum(x.height[i], x.height[j]),
        "overlap": np.maximum(x.static["overlap"][i], x.static["overlap"][j]),
        "coherence": np.minimum(consistency[i], consistency[j]),
    }
    for key in ("intel", "colour"):
        fields[key] = similarity(x.emb[key], i, j)
        if history is None:
            fields[key + "_centered"] = similarity(x.centered[key], i, j)
            fields[key + "_track"] = similarity(x.pooled[key], x.group[i], x.group[j])
        else:
            fields[key + "_centered"] = similarity(history.centered[key], i, j)
            fields[key + "_track"] = similarity(history.pooled[key], i, j)
    return fields


def reciprocal(
    i: np.ndarray, j: np.ndarray, time: np.ndarray, cams: np.ndarray, logits: np.ndarray
) -> csr_matrix:
    """Forward and reverse competition with a no-match alternative in each view.

    Given pair odds, conditioning independent Bernoulli matches on at most
    one partner in a particular camera and second gives odds/(1+sum odds).
    A different camera is a different opportunity. Symmetric support is the
    geometric mean of both directions. This is a graph affinity, not a posterior.
    """
    a, b = np.r_[i, j], np.r_[j, i]
    odds = np.exp(np.clip(np.tile(logits, 2).astype(float), -40, 40))
    dt = time[b] - time[a]
    key = (a * (2 * L + 1) + (dt + L)) * (int(cams.max()) + 1) + cams[b]
    normal = 1.0 + np.bincount(key, weights=odds)[key]
    fwd, rev = np.split(odds / normal, 2)
    support = np.sqrt(fwd * rev)
    return csr_matrix((np.tile(support, 2), (a, b)), shape=(len(time), len(time)))


@dataclass
class Links:
    walk: csr_matrix
    support: np.ndarray
    before: csr_matrix
    after: csr_matrix
    simultaneous: csr_matrix

    @classmethod
    def build(
        cls,
        x: Features,
        model: Predictor,
        topology: Topology | None,
        *,
        horizon: int = L,
        known_distance: bool = True,
    ) -> "Links":
        graphs = cls.variants(
            x, model, {"graph": topology}, horizon=horizon, known_distance=known_distance
        )
        return graphs["graph"]

    @classmethod
    def variants(
        cls,
        x: Features,
        model: Predictor,
        priors: dict[str, Topology | None],
        *,
        horizon: int = L,
        known_distance: bool = True,
    ) -> dict[str, "Links"]:
        if not 0 <= horizon <= L:
            raise ValueError("Lag outside the fitted table")
        i, j = nearby(x.time, horizon)
        fields = edge_features(x, i, j)
        if known_distance:
            fields["distance"] = DIST[x.cam[i], x.cam[j]]
        logits = model.logits(fields) if len(i) else np.empty(0)
        graphs = {}
        for name, topology in priors.items():
            z = logits
            if topology is not None:
                z = z + topology.adjustment(i, j, x.time[j] - x.time[i], x.cam, x.box)
            graphs[name] = cls.from_affinity(x.time, reciprocal(i, j, x.time, x.cam, z))
        return graphs

    @classmethod
    def from_affinity(cls, time: np.ndarray, weights: csr_matrix) -> "Links":
        u = weights.tocoo()
        t = time[u.col] - time[u.row]
        strength = np.asarray(weights.sum(axis=1)).ravel()

        def direction(selected: np.ndarray) -> csr_matrix:
            graph = csr_matrix(
                (u.data[selected], (u.row[selected], u.col[selected])), shape=weights.shape
            )
            mass = np.asarray(graph.sum(axis=1)).ravel()
            return graph.multiply((1 / np.maximum(1.0, mass))[:, None]).tocsr()

        return cls(
            direction(np.ones(len(t), bool)),
            strength,
            direction(t < 0),
            direction(t > 0),
            direction(t == 0),
        )

    def propagate(self, scores: np.ndarray, seed: np.ndarray, seconds: np.ndarray) -> Columns:
        """Multi-step soft transport. No inferred intermediate point is a detection."""
        result = {
            "graph_degree": self.support,
            "past": self.before @ scores,
            "future": self.after @ scores,
            "other_view": self.simultaneous @ scores,
        }
        h = np.column_stack((scores, seed))
        for step in range(1, 17):
            h = self.walk @ h
            if step in (1, 4, 16):
                result[f"walk_{step}"] = h[:, 0].copy()
                result[f"lead_{step}"] = lead(h[:, 0], seconds)
                result[f"anchor_{step}"] = h[:, 1].copy()
        return result
