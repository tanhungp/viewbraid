"""Frozen rankings and single-variable interventions on the same detections."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mtmc.appearance import Attachment, Features
from mtmc.association import Estimator
from mtmc.diffusion import Diffusion, Gallery
from mtmc.fusion import Motion
from mtmc.graph import Graph
from mtmc.links import Links
from mtmc.manual import attach
from mtmc.runtime import LAYOUT
from mtmc.scene import Obs, Seed, norm
from mtmc.search import detector_kind, frozen_index, read_obs
from mtmc.topology import Topology
from mtmc.trajectory import Models


def graph_index(
    s: str, layout: str, models: Path, diffusion: Path
) -> tuple[Models, Diffusion, Topology]:
    cams = LAYOUT[layout]
    detector = detector_kind(s, cams)
    model = Models.read(diffusion, detector)
    obs = read_obs(s, cams)
    x = Features(obs, Motion(s, cams, obs, 10), Attachment.read(s, cams))
    topology = Topology.load(models / "topology.npz")
    links = Links.build(x, Estimator.load(models / "edge.npz"), topology)
    return model, Diffusion.build(Gallery.build(x, model.settings), links.walk), topology


@dataclass
class GenericEdges:
    """Select the original graph's generic cross-view edges, also on the seed."""

    graph: Graph

    def half(self, anchor: Seed, sign: int, variant: int = 1) -> tuple:
        return self.graph.half(anchor, sign, variant=0)


class Controls:
    def __init__(self, recording: str, layout: str, *, complete: bool = False):
        self.recording = recording
        self.complete = complete
        self.index, self.ranker, self.cutoffs = frozen_index(
            recording, layout, rate=None if complete else 10
        )
        self.obs: Obs = self.index.o
        self.motion = self.index.at10 if complete else self.index.motion

    def score(self, seed: Seed, frame: int) -> dict[str, np.ndarray]:
        model = self.motion
        timed = attach(seed, frame, self.recording, model) if (frame - 1) % 30 else seed
        index = self.index
        if self.complete:
            evidence = index.evidence(seed, frame)
            scores = evidence.rank(self.ranker)
            scores["no_refresh"] = evidence["original10"]
        else:
            first, gallery, _ = model.run(index.graph, index.appearance, timed, "multi")
            scores = {
                "cosine": self.obs.feat @ seed.feat,
                "no_refresh": first,
                "gallery10": gallery,
            }
        first_generic, generic, _ = model.run(
            GenericEdges(index.graph), index.appearance, timed, "multi"
        )
        scores["generic"] = generic
        scores["generic_no_refresh"] = first_generic
        return scores


def camera_center(obs: Obs, feat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Subtract a camera's empirical feature mean over the same unlabelled clip."""
    centers = np.zeros((int(obs.cam.max()) + 1, *feat.shape[2:]), dtype=np.float32)
    for cam in np.unique(obs.cam[obs.good]):
        centers[cam] = feat[obs.cam == cam].mean(0)
    return norm(feat - centers[obs.cam]), centers


class VisualControls:
    def __init__(self, obs: Obs, features: np.ndarray):
        self.obs = obs
        self.features = features
        self.dino, self.means = camera_center(obs, features)
        self.intel, self.intel_means = camera_center(obs, obs.feat)

    def score(self, seed: Seed, probe: np.ndarray) -> dict[str, np.ndarray]:
        def center(v: np.ndarray, means: np.ndarray) -> np.ndarray:
            return norm(v - means[seed.c]) if seed.c < len(means) else v

        raw = np.einsum("tmkd,kd->tmk", self.features, probe)
        centered = np.einsum("tmkd,kd->tmk", self.dino, center(probe, self.means))
        return {
            "dino_cls": raw[:, :, 0],
            "dino_parts": raw[:, :, 1:].mean(-1),
            "dino_centered": centered[:, :, 0],
            "parts_centered": centered[:, :, 1:].mean(-1),
            "intel_centered": self.intel @ center(seed.feat, self.intel_means),
        }
