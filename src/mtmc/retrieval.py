"""Load a calibrated research model and score an observed prefix or a whole recording."""

import hashlib
import json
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
    config = load_policy(root, method, layout, detector)
    active = obs.good.copy()
    active[probe.seed.t] = False
    validity = None
    if method == "association":
        motion = Motion(recording, cameras, obs, 10)
        features = Features(obs, motion, Attachment.read(recording, cameras))
        scores = Association.read(features, root).score(probe)[method]
    else:
        model = Models.read(root, detector)
        edge = Estimator.load(root / "edge.npz")
        topology = Topology.load(root / "topology.npz")
        if method in PREFIX:
            active[: probe.seed.t + 1] = False
            x = index(recording, cameras, obs)
            scores = Prefix.build(x, edge, topology, model.settings).scores(probe, model.ranker)[
                method
            ]
        else:
            motion = Motion(recording, cameras, obs, 10)
            x = Features(obs, motion, Attachment.read(recording, cameras))
            walk = Links.build(x, edge, topology).walk
            net = Diffusion.build(Gallery.build(x, model.settings), walk)
            if method == "trajectory":
                moves = model.sequence.moves(x, topology)
                scores = model.scores(net, moves, probe)[method]
            else:
                fields = net.fields(probe)
                if method in QUALITY:
                    predictor = Estimator.load(root / "measurement.npz")
                    validity = x.expand(predictor.score(measurement_fields(x)))
                if method.removeprefix("quality_") == "listwise":
                    scores = x.expand(model.ranker.score(fields))
                else:
                    scores = x.expand(net.fixed(fields))
    values = evidence(scores, active)
    if validity is not None:
        first = np.where(active.any(axis=1), np.where(active, scores, -np.inf).argmax(axis=1), -1)
        values = quality_evidence(values, first, validity)
    posterior = Confidence.load(config["confidence"]).predict(values)
    return scores, active, posterior, config["cutoffs"]
