"""A soft next-view distribution from a known exit, with or without a return time."""

from dataclasses import dataclass

import numpy as np
from scipy.special import softmax

from .graph import DIST

FEATURES = (
    "x",
    "y",
    "log_width",
    "log_height",
    "vx",
    "vy",
    "scale_change",
    "has_history",
    "log_lag",
)
CUES = {
    "frequency": (),
    "distance": (),
    "pair": (),
    "location": FEATURES[:4],
    "movement": FEATURES[:8],
    "timed_pair": ("log_lag",),
    "timed_movement": FEATURES,
}


def design(box: np.ndarray, previous: np.ndarray, lag: np.ndarray) -> np.ndarray:
    """A missing previous view has NaNs. Estimate movement only on consecutive reports."""
    if box.shape != (len(lag), 4) or previous.shape != box.shape:
        raise ValueError("Expected one endpoint and optional previous box per interval")
    extent = box[:, 2:] - box[:, :2]
    if np.any(extent <= 0) or np.any(lag < 1) or not np.isfinite(box).all():
        raise ValueError("Invalid endpoint geometry or elapsed time")
    center = 0.5 * (box[:, :2] + box[:, 2:])
    known = np.isfinite(previous).all(1)
    before = np.where(known[:, None], previous, box)
    old = 0.5 * (before[:, :2] + before[:, 2:])
    velocity = (center - old) / extent[:, 1:2]
    change = np.log(extent[:, 1] / (before[:, 3] - before[:, 1]))
    return np.column_stack((center, np.log(extent), velocity, change, known, np.log(lag)))


def route_classes(cameras: tuple[int, ...]) -> np.ndarray:
    """Encode the same camera separately from a different camera in the same room."""
    distances = DIST[np.ix_(cameras, cameras)]
    return np.where(np.eye(len(cameras), dtype=bool), 0, 1 + distances)


def encoded(values: np.ndarray, mode: str) -> np.ndarray:
    return values[:, [FEATURES.index(k) for k in CUES[mode]]]


def split_weights(
    v: np.ndarray, k: int, n_routes: int, mode: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bias = v[:k]
    routes = np.zeros(n_routes)
    i = k
    if mode != "frequency":
        routes = v[i : i + n_routes]
        i += n_routes
    width = 0 if mode in ("frequency", "distance") else 1 + len(CUES[mode])
    pairs = v[i:].reshape(k, k, width)
    return bias, routes, pairs


@dataclass(frozen=True)
class Forecast:
    cameras: tuple[int, ...]
    mode: str
    weights: np.ndarray
    mean: np.ndarray
    deviation: np.ndarray

    def __post_init__(self) -> None:
        if self.mode not in CUES or len(self.cameras) != len(set(self.cameras)):
            raise ValueError("Invalid handoff model")
        if not self.cameras or min(self.cameras) < 1 or max(self.cameras) >= len(DIST):
            raise ValueError("Unknown camera")
        if self.mean.shape != self.deviation.shape or self.mean.shape != (len(CUES[self.mode]),):
            raise ValueError("Incompatible handoff coefficients")
        if (
            np.any(self.deviation <= 0)
            or not np.isfinite(np.r_[self.mean, self.deviation, self.weights]).all()
        ):
            raise ValueError("Invalid handoff parameters")
        split_weights(
            self.weights, len(self.cameras), int(route_classes(self.cameras).max()) + 1, self.mode
        )

    def logits(self, camera: np.ndarray, values: np.ndarray) -> np.ndarray:
        if values.shape != (len(camera), len(FEATURES)):
            raise ValueError("Endpoint features do not match the source cameras")
        choices = camera[:, None] == np.asarray(self.cameras)
        if not choices.any(1).all():
            raise ValueError("Source outside the selected layout")
        source = choices.argmax(axis=1)
        route = route_classes(self.cameras)
        bias, geometry, pairs = split_weights(
            self.weights, len(self.cameras), int(route.max()) + 1, self.mode
        )
        logits = bias + geometry[route[source]]
        if pairs.shape[2]:
            x = (encoded(values, self.mode) - self.mean) / self.deviation
            z = np.column_stack((np.ones(len(source)), x))
            logits += np.einsum("ijk,ik->ij", pairs[source], z)
        return logits

    def predict(self, camera: np.ndarray, values: np.ndarray) -> np.ndarray:
        return softmax(self.logits(camera, values), axis=1)

    def export(self) -> dict:
        return dict(
            cameras=list(self.cameras),
            mode=self.mode,
            fields=list(CUES[self.mode]),
            weights=self.weights.tolist(),
            mean=self.mean.tolist(),
            deviation=self.deviation.tolist(),
        )

    @classmethod
    def load(cls, payload: dict) -> "Forecast":
        if tuple(payload["fields"]) != CUES[payload["mode"]]:
            raise ValueError("Incompatible handoff feature order")
        return cls(
            tuple(payload["cameras"]),
            payload["mode"],
            np.asarray(payload["weights"]),
            np.asarray(payload["mean"]),
            np.asarray(payload["deviation"]),
        )


def next_view(model: Forecast, last: np.ndarray) -> dict:
    """Rank destinations only when the caller supplies a known departure event."""
    if model.mode != "location" or last.ndim != 2 or last.shape[1] != 5 or not len(last):
        raise ValueError("Expected a location model and one or more camera, xyxy observations")
    cameras = last[:, 0]
    if len(np.unique(cameras)) != len(last):
        raise ValueError("Expected one endpoint per source camera")
    boxes = last[:, 1:]
    x = design(boxes, np.full_like(boxes, np.nan, dtype=float), np.ones(len(boxes)))
    probabilities = model.predict(cameras, x).mean(0)
    return dict(
        condition="next_labelled_view_after_a_gap_or_disjoint_handoff",
        known_departure_required=True,
        destinations=[
            dict(camera=model.cameras[i], probability=float(probabilities[i]))
            for i in np.argsort(-probabilities, kind="stable")
        ],
    )
