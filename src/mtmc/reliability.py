"""Separate measurement validity from identity conditional on a usable box."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .appearance import Columns, Features, dot, group_mean
from .association import Estimator


def measurement_fields(x: Features) -> Columns:
    """Detector and track stability only. No camera name or identity at inference."""
    g = x.group
    out = x.static.copy()
    # The number of other cameras in the layout must not change the box model.
    del out["candidates"]
    center = group_mean(x.center, g)[g]
    out["motion"] = np.linalg.norm(x.center - center, axis=1) / x.height
    out["appearance_variation"] = 1 - np.linalg.norm(group_mean(x.emb["intel"], g), axis=1)[g]
    out["colour_consistency"] = dot(x.emb["colour"], x.pooled["colour"][g])
    for key in ("height", "aspect", "conf", "overlap", "motion"):
        values = out[key]
        mean = np.bincount(g, weights=values) / x.count
        out[key + "_mean"] = mean[g]
        variance = np.bincount(g, weights=(values - mean[g]) ** 2) / x.count
        out[key + "_sd"] = np.sqrt(variance[g])
    return out


@dataclass(frozen=True)
class Reliability:
    eligible: np.ndarray
    identity: Estimator

    @classmethod
    def load(cls, x: Features, path: Path) -> "Reliability":
        eligible = Estimator.load(path / "measurement.npz").score(measurement_fields(x))
        identity = Estimator.load(path / "identity.npz")
        return cls(eligible, identity)

    def combine(self, fields: Columns) -> tuple[np.ndarray, np.ndarray]:
        identity = self.identity.score(fields)
        return identity, identity * self.eligible
