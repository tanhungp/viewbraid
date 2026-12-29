"""Soft ordered camera, clock and position evidence learned on reference sessions."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import logit

from .graph import DIST, L, center, grid

# Use the original spatial resolution and explicit lag horizon for the matched comparison.
SHAPE = (L + 1, 8, 8, 6, 6, 6, 6)


@dataclass(frozen=True)
class Topology:
    camera: np.ndarray
    spatial: np.ndarray
    distance: np.ndarray

    @classmethod
    def estimate(cls, successes: np.ndarray, trials: np.ndarray) -> "Topology":
        """Shrink sparse cells to their camera pair, distance and overall lag frequency.

        A trial is a pair of labelled observations in different cameras. A success
        means both share the same research ID. The result is evidence for an edge,
        not a travel-time guarantee or a calibrated probability on a new recording.
        """
        if (
            successes.shape != SHAPE
            or trials.shape != SHAPE
            or np.any(successes > trials)
            or np.any(successes < 0)
        ):
            raise ValueError("Expected aligned correspondence counts")

        def smooth(x: np.ndarray) -> np.ndarray:
            return gaussian_filter(x.astype("f"), (1, 0, 0, 1, 1, 1, 1), mode="reflect")

        hits, total = smooth(successes), smooth(trials)
        by_pair = (3, 4, 5, 6)
        a, b = hits.sum(axis=by_pair), total.sum(axis=by_pair)
        prior = (a.sum(axis=(1, 2)) + 1) / (b.sum(axis=(1, 2)) + 2)
        distance = np.empty_like(a)
        for d in np.unique(DIST):
            mask = DIST == d
            distance[:, mask] = ((a[:, mask].sum(1) + prior) / (b[:, mask].sum(1) + 1.0))[:, None]
        camera = (a + distance) / (b + 1.0)
        spatial = (hits + camera[:, :, :, None, None, None, None]) / (total + 1.0)
        return cls(camera, spatial.reshape(L + 1, 8, 8, 36, 36), distance)

    def adjustment(
        self, i: np.ndarray, j: np.ndarray, lag: np.ndarray, cam: np.ndarray, box: np.ndarray
    ) -> np.ndarray:
        """Location and ordered-pair log odds in excess of the distance-only model."""
        a, b = cam[i], cam[j]
        x = grid(center(box))
        specific = self.spatial[lag, a, b, x[i], x[j]]
        base = self.distance[lag, a, b]
        eps = np.finfo(self.spatial.dtype).eps
        change = logit(specific.clip(eps, 1 - eps)) - logit(base.clip(eps, 1 - eps))
        return np.where(a != b, change, 0)

    def save(self, path: Path) -> None:
        np.savez_compressed(
            path,
            allow_pickle=False,
            camera=self.camera,
            spatial=self.spatial,
            distance=self.distance,
        )

    @classmethod
    def load(cls, path: Path) -> "Topology":
        with np.load(path, allow_pickle=False) as arr:
            result = cls(arr["camera"], arr["spatial"], arr["distance"])
        for value, shape in (
            (result.camera, (L + 1, 8, 8)),
            (result.distance, (L + 1, 8, 8)),
            (result.spatial, (L + 1, 8, 8, 36, 36)),
        ):
            if (
                value.shape != shape
                or not np.isfinite(value).all()
                or value.min() < 0
                or value.max() > 1
            ):
                raise ValueError("Invalid topology model")
        return result
