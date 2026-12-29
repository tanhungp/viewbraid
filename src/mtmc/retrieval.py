"""Load a calibrated research model and score an observed prefix or a whole recording."""

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .appearance import Attachment, Features, Probe
from .association import Association, Estimator
from .confidence import Confidence, evidence, quality_evidence
from .diffusion import Diffusion, Gallery
from .fusion import Motion
from .links import Links
from .prefix import Prefix, index
from .reliability import measurement_fields
from .scene import Obs
from .topology import Topology
from .trajectory import METHODS as RETROSPECTIVE
from .trajectory import Models

PREFIX = ("prefix_diffusion", "prefix_listwise")
QUALITY = ("quality_diffusion", "quality_listwise")
METHODS = ("association", *RETROSPECTIVE, *QUALITY, *PREFIX)
TEMPORAL = ("edge.npz", "topology.npz")
BASE_FILES = (*TEMPORAL, "direct.npz", "head.npz")
GRAPH_FILES = (*TEMPORAL, "diffusion.json", "trajectory.json")


def load_policy(root: Path, method: str, layout: str, detector: str) -> dict:
    params = json.loads((root / "policy.json").read_text())
    if detector != params["detector"]:
        raise ValueError("Detector and model inputs do not agree")
    if method not in METHODS:
        raise ValueError("Unknown association method")
    layout_config = params["layouts"][layout]
    # Read the original single-method exports as well as the full model set.
    choices = layout_config.get("methods", {"association": layout_config})
    if method not in choices:
        raise ValueError(f"{method} has no fitted policy for this detector and layout")
    files: tuple[str, ...] = BASE_FILES if method == "association" else GRAPH_FILES
    if method in QUALITY:
        files = (*files, "measurement.npz")
    for key in files:
        with (root / key).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != params["files"][key]:
                raise ValueError(f"Model has changed since calibration: {key}")
    return choices[method]


@dataclass(frozen=True)
class Prepared:
    """One calibrated index. Each score call starts from a fresh probe."""

    method: str
    obs: Obs
    rank: Callable[[Probe], np.ndarray]
    confidence: Confidence
    cutoffs: dict
    validity: np.ndarray | None = None

    def score(self, probe: Probe) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
        active = self.obs.good.copy()
        active[probe.seed.t] = False
        if self.method in PREFIX:
            active[: probe.seed.t + 1] = False
        scores = self.rank(probe)
        values = evidence(scores, active)
        if self.validity is not None:
            first = np.where(
                active.any(axis=1), np.where(active, scores, -np.inf).argmax(axis=1), -1
            )
            values = quality_evidence(values, first, self.validity)
        return scores, active, self.confidence.predict(values), self.cutoffs.copy()


def prepare(
    recording: str,
    layout: str,
    cameras: tuple[int, ...],
    detector: str,
    root: Path,
    method: str,
    obs: Obs,
) -> Prepared:
    config = load_policy(root, method, layout, detector)
    validity = None
    if method == "association":
        motion = Motion(recording, cameras, obs, 10)
        features = Features(obs, motion, Attachment.read(recording, cameras))
        association = Association.read(features, root)

        def rank(probe: Probe) -> np.ndarray:
            return association.score(probe)[method]
    else:
        model = Models.read(root, detector)
        edge = Estimator.load(root / "edge.npz")
        topology = Topology.load(root / "topology.npz")
        if method in PREFIX:
            graph = Prefix.build(index(recording, cameras, obs), edge, topology, model.settings)

            def rank(probe: Probe) -> np.ndarray:
                return graph.scores(probe, model.ranker)[method]
        else:
            motion = Motion(recording, cameras, obs, 10)
            x = Features(obs, motion, Attachment.read(recording, cameras))
            walk = Links.build(x, edge, topology).walk
            net = Diffusion.build(Gallery.build(x, model.settings), walk)
            if method == "trajectory":
                moves = model.sequence.moves(x, topology)

                def rank(probe: Probe) -> np.ndarray:
                    return model.scores(net, moves, probe)[method]
            else:
                if method in QUALITY:
                    predictor = Estimator.load(root / "measurement.npz")
                    validity = x.expand(predictor.score(measurement_fields(x)))
                combine = (
                    model.ranker.score
                    if method.removeprefix("quality_") == "listwise"
                    else net.fixed
                )

                def rank(probe: Probe) -> np.ndarray:
                    return x.expand(combine(net.fields(probe)))

    confidence = Confidence.load(config["confidence"])
    return Prepared(method, obs, rank, confidence, config["cutoffs"], validity)


def score(
    recording: str,
    layout: str,
    cameras: tuple[int, ...],
    detector: str,
    root: Path,
    method: str,
    obs: Obs,
    probe: Probe,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Single-probe convenience function. Use prepare for repeated searches."""
    return prepare(recording, layout, cameras, detector, root, method, obs).score(probe)
