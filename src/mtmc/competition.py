"""Counter-queries from the source view and soft competition for each later or earlier box."""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from scipy.special import expit, logit

from .appearance import Columns, Features, Probe, matrix
from .diffusion import Diffusion, Ranker
from .scene import Seed, iou

METHODS = ("independent", "competition", "listwise_competition", "competition_generic")


def source_slots(x: Features, probe: Probe) -> np.ndarray:
    a = probe.seed
    return np.flatnonzero((x.time == a.t) & (x.cam == a.c))


def view_groups(time: np.ndarray, cam: np.ndarray) -> np.ndarray:
    """Each camera competes separately. Two simultaneous views may both be right."""
    return np.unique(time * (cam.max() + 1) + cam, return_inverse=True)[1]


def alternatives(net: Diffusion, probe: Probe) -> Iterator[tuple[int | None, Columns]]:
    """Keep the original source and every measurement in the same view. No lookups by identity."""
    x = net.gallery.x
    a = probe.seed
    slots = source_slots(x, probe)
    for i in [None, *slots.tolist()]:
        if i is None:
            p = probe
            overlap = similarity = confidence = 0.0
        else:
            seed = Seed(a.t, a.c, x.box[i], x.emb["intel"][i], x.emb["colour"][i])
            p = Probe(seed, a.t * 30 + 1)
            overlap = float(iou(a.box[None], seed.box[None])[0, 0])
            similarity = float(seed.feat @ a.feat)
            confidence = float(x.conf[i])
        base = net.fields(p)
        yield (
            i,
            {
                **base,
                "bias": np.ones(len(x.time)),
                "same_view": x.cam == a.c,
                "log_lag": np.log1p(abs(x.time - a.t)),
                "alternative": np.full(len(x.time), i is not None),
                "source_overlap": np.full(len(x.time), overlap),
                "source_similarity": np.full(len(x.time), similarity),
                "source_conf": np.full(len(x.time), confidence),
            },
        )


def with_null(logits: np.ndarray, group: np.ndarray) -> np.ndarray:
    """Normalize the matched weights against one unmatched alternative per view."""
    maximum = np.zeros(int(group.max()) + 1)
    np.maximum.at(maximum, group, logits)
    scaled = np.exp(logits - maximum[group])
    return scaled / (np.exp(-maximum) + np.bincount(group, weights=scaled))[group]


@dataclass(frozen=True)
class Availability:
    free: np.ndarray
    steps: int
    residual: float
    converged: bool


def availability(
    logits: np.ndarray, group: np.ndarray, *, tolerance: float = 1e-6, iterations: int = 256
) -> Availability:
    """Williams and Lau's sum-product updates on the *other* rows of a partial matching.

    For source i and observation j, a_ij is its offer divided by the outside
    option plus the other available observations in j's camera and report.
    The reverse message b_ji excludes row i. The selected row sees all offers.
    """
    if (
        logits.ndim != 2
        or group.shape != (logits.shape[1],)
        or not len(group)
        or group.min() < 0
        or not np.isfinite(logits).all()
        or tolerance <= 0
        or iterations < 1
    ):
        raise ValueError("Expected a finite source by observation matrix and view groups")
    n, m = logits.shape
    if n == 0:
        return Availability(np.ones(m), 0, 0.0, True)
    # Keep sums representable under extreme scores. This scale is unused at ordinary odds.
    limit = np.log(np.finfo(float).max) - np.log(2 * max(m, n))
    weight = np.exp(np.minimum(logits.astype(float), limit))
    views = int(group.max()) + 1
    codes = (np.arange(n)[:, None] * views + group).ravel()
    reverse = np.ones_like(weight)
    for step in range(1, iterations + 1):
        terms = weight * reverse
        sums = np.bincount(codes, weights=terms.ravel())
        other = sums[codes].reshape(n, m) - terms
        offer = weight / (1 + np.maximum(0, other))
        total = offer.sum(axis=0)
        updated = 1 / (1 + np.maximum(0, total - offer))
        delta = float(np.max(np.abs(updated - reverse)))
        reverse = updated
        if delta <= tolerance:
            return Availability(1 / (1 + total), step, delta, True)
    return Availability(1 / (1 + total), iterations, delta, False)


def predict(
    net: Diffusion, ranker: Ranker, probe: Probe, weights: dict[str, float]
) -> tuple[dict[str, np.ndarray], Availability]:
    """Independent and competing predictions use identical learned logits."""
    x = net.gallery.x
    group = view_groups(x.time, x.cam)
    rows = []
    for i, fields in alternatives(net, probe):
        if fields.keys() != weights.keys():
            raise ValueError("Incompatible competing-query model")
        if i is None:
            baseline = ranker.score({k: v for k, v in fields.items() if k in ranker.weights})
        rows.append(matrix(fields) @ np.array([weights[k] for k in fields]))
    joint = np.stack(rows)
    result = availability(joint[1:], group)
    discount = np.log(result.free)
    return {
        "listwise": baseline,
        "independent": with_null(joint[0], group),
        "competition": with_null(joint[0] + discount, group),
        "listwise_competition": expit(logit(baseline) + discount),
    }, result
