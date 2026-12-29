"""Use non-local appearance neighborhoods alongside short, route-aware temporal links."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import expit, softmax

from .appearance import Columns, Features, Probe, group_mean, matrix
from .scene import norm


@dataclass(frozen=True)
class Settings:
    neighbors: int = 128
    temperature: float = 12.0

    def __post_init__(self) -> None:
        if self.neighbors < 1 or not (0 < self.temperature < np.inf):
            raise ValueError("Expected a positive neighborhood size and inverse temperature")


def retrieval(
    vectors: np.ndarray, group: np.ndarray, settings: Settings, *, batch: int = 256
) -> csr_matrix:
    """Row-stochastic neighbors from other tracks, independent of the clicked person.

    Compute exact nearest neighbors in blocks. A long local track contributes many
    near duplicates. Weight each vote by inverse square root of the track length.
    A row with no outside neighbors stays empty. It keeps its own observation.
    """
    n = len(group)
    if not n or len(vectors) != n or batch < 1 or np.any(group < 0):
        raise ValueError("Expected aligned nonempty features and track groups")
    k = min(n, settings.neighbors)
    log_count = np.log(np.bincount(group)[group])
    indices = np.empty((n, k), dtype=np.int32)
    weights = np.zeros((n, k), dtype=np.float32)
    for start in range(0, n, batch):
        rows = slice(start, start + batch)
        cos = vectors[rows] @ vectors.T
        cos[group[rows, None] == group] = -np.inf
        neighbors = np.argpartition(-cos, k - 1, axis=1)[:, :k]
        indices[rows] = neighbors
        local = np.take_along_axis(cos, neighbors, axis=1)
        valid = np.isfinite(local).any(axis=1)
        logits = settings.temperature * local - 0.5 * log_count[neighbors]
        weights[rows][valid] = softmax(logits[valid], axis=1)
    graph = csr_matrix(
        (weights.ravel(), indices.ravel(), np.arange(0, weights.size + 1, k)), shape=(n, n)
    )
    graph.eliminate_zeros()
    graph.sort_indices()
    return graph


@dataclass
class Gallery:
    x: Features
    settings: Settings
    offset: np.ndarray
    tracks: np.ndarray
    mixed: np.ndarray
    remote: csr_matrix

    @classmethod
    def build(cls, x: Features, settings: Settings = Settings()) -> "Gallery":
        vectors = x.emb["intel"]
        offset = vectors.mean(axis=0)
        centered = norm(vectors - offset)
        tracks = norm(group_mean(centered, x.group))
        mixed = norm(centered + tracks[x.group])
        remote = retrieval(mixed, x.group, settings)
        return cls(x, settings, offset, tracks, mixed, remote)

    def anchor(self, probe: Probe) -> np.ndarray:
        x = self.x
        support = x.attachment.weights(probe.seed, probe.frame, x.tracks)
        return norm(norm(probe.seed.feat - self.offset) + support @ self.tracks)


def update(vectors: np.ndarray, query: np.ndarray, beta: float) -> np.ndarray:
    """An auxiliary query view. No detection is returned or accepted at this step."""
    distribution = softmax(beta * (vectors @ query))
    return norm(query + distribution @ vectors)


def competing_mass(x: Features, weights: np.ndarray) -> np.ndarray:
    """An alternative crop in the same camera and tick is soft negative evidence."""
    key = x.time * (int(x.cam.max()) + 1) + x.cam
    return np.bincount(key, weights=weights)[key] - weights


@dataclass
class Diffusion:
    gallery: Gallery
    temporal: csr_matrix
    layers: tuple[np.ndarray, ...]

    @classmethod
    def build(cls, gallery: Gallery, temporal: csr_matrix) -> "Diffusion":
        if temporal.shape != gallery.remote.shape:
            raise ValueError("Temporal and appearance indices must have the same nodes")
        previous = gallery.mixed
        layers = []
        for walk in (gallery.remote, temporal, gallery.remote):
            previous = norm(previous + walk @ previous)
            layers.append(previous)
        return cls(gallery, temporal, tuple(layers))

    def fields(self, probe: Probe) -> Columns:
        """Keep the original seed and updated representations as separate signals."""
        g = self.gallery
        x = g.x
        beta = g.settings.temperature
        anchor = g.anchor(probe)
        query = anchor
        out = {
            "crop": x.emb["intel"] @ probe.seed.feat,
            "mixed": g.mixed @ anchor,
        }
        for k, nodes in enumerate(self.layers, 1):
            query = update(nodes, query, beta)
            out[f"layer_{k}"] = nodes @ query
        final = self.layers[-1]
        score = out["layer_3"]
        out["reference"] = final @ anchor
        out["local"] = self.temporal @ score
        out["detector"] = x.conf
        out["overlap"] = x.static["overlap"]
        out["colour"] = x.emb["colour"] @ probe.seed.col
        weights = softmax(beta * score)
        negative = competing_mass(x, weights)
        out["distractor"] = final @ norm(negative @ final)
        return out

    @staticmethod
    def fixed(fields: Columns) -> np.ndarray:
        """Equal residual weights. Bounded similarity, without learned ranking coefficients."""
        return (0.5 + 0.25 * (fields["layer_3"] + fields["local"])).clip(0, 1)


def sequence_fields(fields: Columns) -> Columns:
    return {"measurement": np.ones_like(fields["crop"]), **fields}


@dataclass(frozen=True)
class Ranker:
    weights: dict[str, float]
    slope: float
    intercept: float

    def __post_init__(self) -> None:
        if (
            not self.weights
            or not np.isfinite([*self.weights.values(), self.slope, self.intercept]).all()
        ):
            raise ValueError("Invalid ranking coefficients")
        if self.slope <= 0:
            raise ValueError("Decision scaling must preserve ordering")

    def score(self, fields: Columns) -> np.ndarray:
        if fields.keys() != self.weights.keys():
            raise ValueError("Incompatible ranking features")
        value = matrix(fields) @ np.array([self.weights[k] for k in fields])
        return expit(self.slope * value + self.intercept)
