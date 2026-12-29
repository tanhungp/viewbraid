"""Fit-free inference for the common diffusion, listwise and structured comparisons."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .appearance import Probe
from .diffusion import Diffusion, Ranker, Settings, sequence_fields
from .sequence import Parameters

METHODS = ("diffusion", "listwise", "trajectory")


@dataclass(frozen=True)
class Models:
    settings: Settings
    ranker: Ranker
    sequence: Parameters

    @classmethod
    def read(cls, path: Path, detector: str) -> "Models":
        point = json.loads((path / "diffusion.json").read_text())
        pathwise = json.loads((path / "trajectory.json").read_text())
        if (
            point["settings"] != pathwise["settings"]
            or point["training"] != pathwise["training"]
            or point["detector"] != detector
            or pathwise["detector"] != detector
        ):
            raise ValueError("Diffusion and trajectory models refer to different measurements")
        if not pathwise["fit"]["converged"]:
            raise ValueError("Unfinished trajectory fit")
        return cls(
            Settings(**point["settings"]),
            Ranker(**point["ranker"]),
            Parameters(**pathwise["trajectory"]),
        )

    def scores(self, net: Diffusion, moves: np.ndarray, probe: Probe) -> dict[str, np.ndarray]:
        x = net.gallery.x
        fields = net.fields(probe)
        return {
            "diffusion": x.expand(net.fixed(fields)),
            "listwise": x.expand(self.ranker.score(fields)),
            "trajectory": self.sequence.infer(x, sequence_fields(fields), moves, probe),
        }
