"""Retrospective query association from measured observations and an immutable probe."""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from scipy.special import expit

from .appearance import Columns, Features, Probe, dot, lead, matrix
from .links import Links
from .model_io import FrozenTrees
from .scene import norm
from .topology import Topology


class BinaryPredictor(Protocol):
    def decision_function(self, x: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class Estimator:
    names: tuple[str, ...]
    model: BinaryPredictor

    @classmethod
    def load(cls, path: Path) -> "Estimator":
        model = FrozenTrees(path, schema=None)
        if len(model.schema) != model.features or len(set(model.schema)) != model.features:
            raise ValueError("Ambiguous model schema")
        return cls(model.schema, model)

    def logits(self, fields: Columns) -> np.ndarray:
        if tuple(fields) != self.names:
            raise ValueError("Inference columns do not match the fitted model")
        return self.model.decision_function(matrix(fields))

    def score(self, fields: Columns) -> np.ndarray:
        return expit(self.logits(fields))


def external_similarity(vectors: np.ndarray, tracks: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Compare with a soft reference bank, excluding every observation of this track.

    Subtracting the contribution of the entire local track avoids rewarding a long
    track merely for being similar to itself. Empty banks carry no evidence.
    """
    by_track = np.zeros((int(tracks.max()) + 1, vectors.shape[1]), dtype=float)
    np.add.at(by_track, tracks, weight[:, None] * vectors)
    remainder = by_track.sum(axis=0) - by_track
    return dot(vectors, norm(remainder)[tracks])


def association_fields(x: Features, fields: Columns, direct: np.ndarray, links: Links) -> Columns:
    """Use soft local, simultaneous and remote evidence without any accepted decisions."""
    out = {
        "direct": direct,
        "direct_lead": lead(direct, x.time),
        "track_mean": (np.bincount(x.group, weights=direct) / x.count)[x.group],
    }
    for key in (
        "intel",
        "intel_lead",
        "intel_pooled",
        "intel_pooled_lead",
        "colour",
        "versus_competitor",
        "coherence",
        "overlap",
        "local_count",
        "link",
        "conf",
        "track_support",
        "attachment",
        "same_camera",
        "elapsed",
    ):
        out[key] = fields[key]
    out.update(links.propagate(direct, fields["track_support"], x.time))
    key = x.time * (int(x.cam.max()) + 1) + x.cam
    competitors = (np.bincount(key, weights=direct)[key] - direct) * (1.0 - direct)
    for name, vectors in (("appearance", x.emb["intel"]), ("centered", x.centered["intel"])):
        positive = external_similarity(vectors, x.group, direct**2)
        negative = external_similarity(vectors, x.group, competitors)
        out[name + "_positive"] = positive
        out[name + "_margin"] = positive - negative
        out[name + "_lead"] = lead(positive, x.time)
    return out


@dataclass
class Association:
    """Per-recording index shared by all queries. It does not receive any labels."""

    features: Features
    direct: Estimator
    head: Estimator
    graphs: dict[str, Links]

    @classmethod
    def read(cls, x: Features, path: Path, *, ablations: bool = False) -> "Association":
        direct = Estimator.load(path / "direct.npz")
        head = Estimator.load(path / "head.npz")
        edge = Estimator.load(path / "edge.npz")
        priors: dict[str, Topology | None] = {"association": Topology.load(path / "topology.npz")}
        if ablations:
            priors.update(distance_only=None, shifted=Topology.load(path / "shifted.npz"))
        graphs = Links.variants(x, edge, priors)
        if ablations:
            graphs["association_generic"] = Links.build(
                x, Estimator.load(path / "generic.npz"), None, known_distance=False
            )
        return cls(x, direct, head, graphs)

    def score(self, probe: Probe, *, controls: bool = False) -> dict[str, np.ndarray]:
        x = self.features
        fields = x.query(probe)
        base = self.direct.score(fields)
        scores = {}
        if controls:
            scores = {
                "direct": x.expand(base),
                "pooled": x.expand(fields["intel_pooled"]),
                "seed_mix": x.expand(fields["intel_seed_mix"]),
            }
        for name, links in self.graphs.items():
            z = association_fields(x, fields, base, links)
            scores[name] = x.expand(self.head.score(z))
        return scores
