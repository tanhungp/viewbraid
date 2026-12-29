"""A distribution over the next measured box and waiting through the end of observation."""

from dataclasses import dataclass

import numpy as np

from .appearance import Columns, Features
from .bridge import Endpoints, Routes, path_sums

VARIANTS = ("arrival", "arrival_generic", "arrival_permuted", "starts_only")


def denominators(group: np.ndarray, score: np.ndarray, size: int) -> np.ndarray:
    """Log of one plus the sum of candidate odds, per source and report time."""
    if score.shape != group.shape or not np.isfinite(score).all():
        raise ValueError("Expected aligned finite logits")
    peak = np.zeros(size)
    np.maximum.at(peak, group, score)
    total = np.bincount(group, weights=np.exp(score - peak[group]), minlength=size)
    return peak + np.log(total + np.exp(-peak))


def log_probabilities(
    time: np.ndarray, row: np.ndarray, slot: np.ndarray, score: np.ndarray, count: int
) -> tuple[np.ndarray, np.ndarray]:
    """Factor return probability into waiting until this tick and choosing this measurement."""
    if len(slot) != len(row) or count < 1 or not len(time):
        raise ValueError("Need a nonempty clock and aligned rows")
    width = int(time.max()) + 1
    group = row * width + time[slot]
    normal = denominators(group, score, count * width)
    # Cumulative negative log survival includes this tick's normalizer.
    spent = np.cumsum(normal.reshape(count, width), axis=1)
    return score - spent.ravel()[group], -spent[:, -1]


def visual(x: Features, e: Endpoints, i: np.ndarray, j: np.ndarray) -> Columns:
    """Every later measured box is a candidate, even inside an existing local track."""
    a = e.last[i]
    lag = x.time[j] - e.end[i]
    if (lag < 1).any():
        raise ValueError("A next observation is strictly later")
    same = x.cam[a] == x.cam[j]
    distance = np.linalg.norm(x.center[a] - x.center[j], axis=1)
    distance /= np.sqrt(x.height[a] * x.height[j])
    group = x.group[j]
    crowd = x.static["overlap"]
    fields = dict(
        bias=np.ones(len(i)),
        log_delay=np.log(lag),
        reciprocal_delay=1.0 / lag,
        same_camera=same,
        motion=same * np.log1p(distance),
        same_camera_scale=same * np.abs(np.log(x.height[a] / x.height[j])),
        min_conf=np.minimum(x.conf[a], x.conf[j]),
        min_length=np.log(np.minimum(x.count[i], x.count[group])),
        overlap=np.maximum(crowd[a], crowd[j]),
        fresh=e.first[group] == j,
        log_age=np.log1p(x.time[j] - e.start[group]),
    )
    sources, local = np.unique(i, return_inverse=True)
    for key in ("intel", "colour"):
        raw = x.emb[key]
        fields[key + "_crop"] = (raw[e.last[sources]] @ raw.T)[local, j]
        for label, values in (("track", x.pooled[key]), ("centered", x.center_pooled[key])):
            fields[key + "_" + label] = (values[sources] @ values.T)[local, group]
    return fields


def score(fields: Columns, coefficients: dict[str, float]) -> np.ndarray:
    if fields.keys() != coefficients.keys():
        raise ValueError("Wrong arrival model features")
    result = np.zeros(len(fields["bias"]))
    for name, values in fields.items():
        result += coefficients[name] * values.astype(float)
    return result


@dataclass
class Forecast:
    """Aggregate incoming evidence by local token and retain the five most likely observations."""

    links: np.ndarray
    absent: np.ndarray
    best: np.ndarray
    probability: np.ndarray

    @classmethod
    def empty(cls, n: int) -> "Forecast":
        return cls(np.zeros((n, n)), np.ones(n), np.full((n, 5), -1, dtype=int), np.zeros(n))

    def add(
        self,
        start: int,
        count: int,
        x: Features,
        row: np.ndarray,
        slot: np.ndarray,
        logits: np.ndarray,
    ) -> None:
        logp, lognone = log_probabilities(x.time, row, slot, logits, count)
        p = np.exp(logp)
        n = len(self.links)
        subset = slice(start, start + count)
        self.links[subset] = np.bincount(
            row * n + x.group[slot], weights=p, minlength=count * n
        ).reshape(count, n)
        self.absent[subset] = np.exp(lognone)
        order = np.full((count, len(x.time)), -np.inf)
        order[row, slot] = logp
        ix = np.argsort(-order, axis=1, kind="stable")[:, :5]
        ranked = np.take_along_axis(order, ix, axis=1)
        self.best[subset, : ix.shape[1]] = np.where(np.isfinite(ranked), ix, -1)
        self.probability[subset] = np.exp(ranked[:, 0])

    def check(self, e: Endpoints) -> None:
        np.testing.assert_allclose(self.links.sum(1) + self.absent, 1.0, atol=1e-9, rtol=0)
        if np.any(self.links[e.end[:, None] >= e.end]):
            raise ValueError("Only tracks ending later can receive mass")


def propagation_controls(
    e: Endpoints, forecast: Forecast, tracks: np.ndarray, reliability: np.ndarray
) -> dict[str, np.ndarray]:
    """Vary propagation depth and the estimated eligibility of each source endpoint."""
    if reliability.shape != (len(e.end),) or not np.all((0 <= reliability) & (reliability <= 1)):
        raise ValueError("Expected an alignment probability for each source")
    links = forecast.links
    weighted = reliability[:, None] * links
    return {
        "arrival_local": tracks + (links + links.T) @ tracks,
        "arrival_weighted": path_sums(e.end, weighted, tracks),
        "arrival_local_weighted": tracks + (weighted + weighted.T) @ tracks,
    }


def predict(
    x: Features,
    e: Endpoints,
    routes: Routes,
    coefficients: dict[str, float],
    generic: dict[str, float],
    *,
    batch: int = 32,
) -> dict[str, Forecast]:
    """Compute the four fixed variants in bounded blocks of sources, without grading labels."""
    if batch < 1:
        raise ValueError("Expected a positive batch size")
    n = len(e.first)
    out = {name: Forecast.empty(n) for name in VARIANTS}
    for start in range(0, n, batch):
        count = min(n - start, batch)
        row, j = np.nonzero(e.end[start : start + count, None] < x.time)
        if not len(row):
            continue
        i = row + start
        fields = visual(x, e, i, j)
        out["arrival_generic"].add(start, count, x, row, j, score(fields, generic))
        for changed in (False, True):
            spatial = routes.at_boxes(x.cam, x.box, x.box, e.last[i], j, permute=changed)
            z = score(fields | spatial, coefficients)
            name = "arrival_permuted" if changed else "arrival"
            out[name].add(start, count, x, row, j, z)
            if not changed:
                take = fields["fresh"]
                out["starts_only"].add(start, count, x, row[take], j[take], z[take])
    for result in out.values():
        result.check(e)
    return out
