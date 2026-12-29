"""Match local track endpoints with partial, entropy-regularized assignment."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import expit, log_softmax, logit, softmax

from .appearance import Columns, Features, Probe
from .diffusion import Diffusion, Gallery, Ranker, competing_mass
from .graph import DIST
from .handoff import Forecast, design
from .scene import norm


@dataclass
class Assignment:
    """Mass on a match, and separate unused mass for each exit and entry."""

    links: np.ndarray
    exit_slack: np.ndarray
    entry_slack: np.ndarray
    value: float
    residual: float

    @classmethod
    def solve(cls, scores: np.ndarray, tolerance: float = 1e-8) -> "Assignment":
        """Maximize linear scores plus entropy on matches and unmatched endpoints.

        Set negative infinity only for pairs outside the consecutive-fragment problem.
        With exit and entry slack a and b, stationarity gives P_ij = a_i exp(s_ij) b_j.
        The two marginal equations then determine a and b. The optimal value omits
        the zero-score contribution of a fully unmatched assignment. Its derivative
        with respect to the scores is the matrix of match weights.
        """
        if scores.ndim != 2 or not scores.size or tolerance <= 0:
            raise ValueError("Expected a nonempty assignment matrix and positive tolerance")
        with np.errstate(over="raise", invalid="raise"):
            w = np.exp(scores.astype(float))
        if not np.isfinite(w).all():
            raise ValueError("Invalid score matrix")
        b = 1 / np.sqrt(1 + w.sum(0))
        for _ in range(5000):
            a = 1 / (1 + w @ b)
            b = 1 / (1 + w.T @ a)
            error = float(np.max(np.abs(a * (1 + w @ b) - 1)))
            if error <= tolerance:
                break
        else:
            raise ArithmeticError(f"Partial matching did not converge: {error}")
        mass = w * a[:, None] * b
        objective = -np.log(a).sum() - np.log(b).sum() - mass.sum()
        return cls(mass, a, b, float(objective), error)


@dataclass
class Endpoints:
    first: np.ndarray
    last: np.ndarray
    start: np.ndarray
    end: np.ndarray
    camera: np.ndarray
    entry: np.ndarray
    exit: np.ndarray

    @classmethod
    def build(cls, x: Features) -> "Endpoints":
        m = len(x.count)
        first = np.full(m, len(x.time), int)
        last = np.full(m, -1, int)
        np.minimum.at(first, x.group, np.arange(len(x.time)))
        np.maximum.at(last, x.group, np.arange(len(x.time)))
        cam = x.cam[first]
        if not np.array_equal(cam[x.group], x.cam):
            raise ValueError("Local track cannot span cameras")
        return cls(first, last, x.time[first], x.time[last], cam, x.box[first], x.box[last])

    def pairs(self) -> tuple[np.ndarray, np.ndarray]:
        # This graph connects non-overlapping fragments. Overlapping and
        # simultaneous measurements stay linked in the original diffusion graph.
        i, j = np.nonzero(self.end[:, None] < self.start)
        return i, j


@dataclass(frozen=True)
class Routes:
    forward: Forecast
    reverse: Forecast
    entries: Forecast
    exits: Forecast

    def export(self) -> dict:
        return {name: model.export() for name, model in vars(self).items()}

    @classmethod
    def load(cls, data: dict) -> "Routes":
        return cls(**{k: Forecast.load(v) for k, v in data.items()})

    def evidence(
        self, ends: Endpoints, i: np.ndarray, j: np.ndarray, *, permute: bool = False
    ) -> Columns:
        return self.at_boxes(ends.camera, ends.entry, ends.exit, i, j, permute=permute)

    def at_boxes(
        self,
        cam: np.ndarray,
        entry: np.ndarray,
        exit: np.ndarray,
        i: np.ndarray,
        j: np.ndarray,
        *,
        permute: bool = False,
    ) -> Columns:
        """Apply the forward and reverse location models at two measured boxes."""
        cameras = np.asarray(self.forward.cameras)
        if permute:
            rng = np.random.default_rng(77)
            other = rng.permutation(cameras)
            while np.any(other == cameras):
                other = rng.permutation(cameras)
            cam = other[(cam[:, None] == cameras).argmax(1)]
        mapped = (cam[:, None] == cameras).argmax(1)

        def forecast(boxes: np.ndarray, model: Forecast) -> np.ndarray:
            x = design(boxes, np.full_like(boxes, np.nan, dtype=float), np.ones(len(boxes)))
            return log_softmax(model.logits(cam, x), axis=1)

        enter = forecast(exit, self.forward) - forecast(exit, self.entries)
        leave = forecast(entry, self.reverse) - forecast(entry, self.exits)
        return {
            "distance": DIST[cam[i], cam[j]],
            "handoff": 0.5 * (enter[i, mapped[j]] + leave[j, mapped[i]]),
        }


def features(x: Features, ends: Endpoints, i: np.ndarray, j: np.ndarray) -> Columns:
    """Candidate formation uses only time order, including arbitrarily long gaps."""
    a, b = ends.last[i], ends.first[j]
    lag = x.time[b] - x.time[a]
    if np.any(lag < 1):
        raise ValueError("Overlapping fragments do not form an endpoint pair")
    same = x.cam[a] == x.cam[b]
    displacement = np.linalg.norm(x.center[a] - x.center[b], axis=1) / np.sqrt(
        x.height[a] * x.height[b]
    )
    overlap = x.static["overlap"]
    value = {
        "bias": np.ones(len(a)),
        "log_delay": np.log(lag),
        "reciprocal_delay": 1.0 / lag,
        "same_camera": same,
        "motion": same * np.log1p(displacement),
        "same_camera_scale": same * np.abs(np.log(x.height[a] / x.height[b])),
        "min_conf": np.minimum(x.conf[a], x.conf[b]),
        "min_length": np.log(np.minimum(x.count[i], x.count[j])),
        "overlap": np.maximum(overlap[a], overlap[b]),
    }
    for name in ("intel", "colour"):
        for key, u, v in (
            ("crop", x.emb[name][ends.last], x.emb[name][ends.first]),
            ("track", x.pooled[name], x.pooled[name]),
            ("centered", x.center_pooled[name], x.center_pooled[name]),
        ):
            value[f"{name}_{key}"] = (u @ v.T)[i, j]
    return value


@dataclass(frozen=True)
class Model:
    weights: dict[str, float]
    routes: Routes | None

    def predict(
        self,
        ends: Endpoints,
        i: np.ndarray,
        j: np.ndarray,
        measured: Columns,
        *,
        permute: bool = False,
    ) -> Assignment:
        values = measured
        if self.routes is not None:
            values = values | self.routes.evidence(ends, i, j, permute=permute)
        if values.keys() != self.weights.keys():
            raise ValueError("Unknown endpoint feature schema")
        scores = np.full((len(ends.first), len(ends.first)), -np.inf)
        scores[i, j] = sum(self.weights[k] * values[k] for k in values)
        return Assignment.solve(scores)

    def export(self) -> dict:
        return dict(weights=self.weights, routes=self.routes.export() if self.routes else None)

    @classmethod
    def load(cls, data: dict) -> "Model":
        return cls(data["weights"], Routes.load(data["routes"]) if data["routes"] else None)


def propagate(ends: Endpoints, links: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """Sum endpoint evidence over all forward and backward paths, counting self once.

    Fragment links are strictly chronological. Triangular solves give the finite
    path sums exactly without a time-decay constant or a maximum number of hops.
    """
    n = len(ends.first)
    if links.shape != (n, n) or len(vectors) != n or np.any(links < 0):
        raise ValueError("Expected compatible nonnegative matching weights")
    if np.any(links[ends.end[:, None] >= ends.start] != 0):
        raise ValueError("Endpoint assignment must be acyclic in time")
    return path_sums(ends.start, links, vectors)


def path_sums(clock: np.ndarray, links: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """Sum weighted paths on a graph with a strictly increasing ordering variable."""
    n = len(clock)
    if (
        links.shape != (n, n)
        or len(vectors) != n
        or not np.isfinite(links).all()
        or np.any(links < 0)
        or np.any(links[clock[:, None] >= clock] != 0)
    ):
        raise ValueError("Link graph must follow a strictly increasing clock")
    order = np.argsort(clock, kind="stable")
    system = np.eye(n) - links[np.ix_(order, order)]
    x = vectors[order]
    past = solve_triangular(system, x, trans="T", unit_diagonal=True)
    future = solve_triangular(system, x, unit_diagonal=True)
    return (past + future - x)[np.argsort(order)]


def augment(net: Diffusion, ends: Endpoints, match: Assignment) -> Diffusion:
    """Change only pooled track evidence, leaving short links and retrieval neighbors fixed."""
    return repool(net, propagate(ends, match.links, net.gallery.tracks))


def repool(net: Diffusion, vectors: np.ndarray) -> Diffusion:
    """Keep the same remote graph while replacing the pooled local descriptors."""
    g: Gallery = net.gallery
    tracks = norm(vectors).astype(g.tracks.dtype)
    node = norm(g.x.emb["intel"] - g.offset)
    new = replace(g, tracks=tracks, mixed=norm(node + tracks[g.x.group]))
    return Diffusion.build(new, net.temporal)


def contrast(net: Diffusion, probe: Probe, ranker: Ranker) -> tuple[np.ndarray, np.ndarray]:
    """Add signed evidence from simultaneous distractors to the regular listwise logit."""
    g = net.gallery
    x = g.x
    z = ranker.score(net.fields(probe))
    a = g.anchor(probe)
    # Fixed exploratory scales from the development-only comparison.
    weights = softmax(16 * (g.mixed @ a))
    positive = norm(weights @ g.mixed)
    negative = norm(competing_mass(x, weights) @ g.mixed)
    signed = g.mixed @ norm(a + positive - negative)
    return z, expit(0.5 * (logit(z.clip(1e-7, 1 - 1e-7)) + 8 * signed))
