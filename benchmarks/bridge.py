"""Fit a partial transport model for chronological fragments on the two reference recordings."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from mtmc.appearance import Features
from mtmc.bridge import Assignment, Endpoints, Model, Routes, features
from mtmc.runtime import LAYOUT, WORK, store_json
from mtmc.search import detector_kind

from .corpus import SPLITS
from .handoff import Choice, events
from .train import Dataset


def fit_routes(layout: str, parts: tuple[str, ...]) -> Routes:
    """Location and reverse location, with frequency models to remove the marginal rate."""
    cams = LAYOUT[layout]
    start = [e for s in parts for e in events(s, layout)[0]]
    end = [e for s in parts for e in events(s, layout, reverse=True)[0]]
    # A fixed unit ridge penalty keeps the held-out recording out of the fitted cues.
    return Routes(
        Choice.make(start, cams, "location").fit(1.0),
        Choice.make(end, cams, "location").fit(1.0),
        Choice.make(start, cams, "frequency").fit(1.0),
        Choice.make(end, cams, "frequency").fit(1.0),
    )


def targets(ends: Endpoints, seconds: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """An exit can link to starts at the very next observed instant for the same subject.

    Observations overlapping across the gap may prevent a link. An old matched track
    still in progress does not have a new entry point. Unaligned endpoints have no
    eligible continuation in this particular evaluation task.
    """
    after = np.full(len(ends.first), -1)
    exits = ids[ends.last]
    entries = ids[ends.first]
    for key in np.unique(ids[ids >= 0]):
        observed = np.unique(seconds[ids == key])
        use = np.flatnonzero(exits == key)
        index = np.searchsorted(observed, ends.end[use], side="right")
        after[use] = np.r_[observed, -1][index]
    truth = (entries[None, :] == exits[:, None]) & (ends.start[None, :] == after[:, None])
    outgoing = truth.sum(1)[:, None]
    incoming = truth.sum(0)[None, :]
    y = truth / np.maximum(1, np.maximum(outgoing, incoming))
    if np.any(y.sum(0) > 1 + 1e-9) or np.any(y.sum(1) > 1 + 1e-9):
        raise AssertionError("Invalid partial assignment")
    return y


@dataclass
class Example:
    n: int
    i: np.ndarray
    j: np.ndarray
    columns: tuple[str, ...]
    values: np.ndarray
    target: np.ndarray

    @classmethod
    def make(cls, x: Features, ids: np.ndarray, route: Routes) -> "Example":
        ends = Endpoints.build(x)
        i, j = ends.pairs()
        fields = features(x, ends, i, j) | route.evidence(ends, i, j)
        y = targets(ends, x.time, ids)
        values = np.ascontiguousarray(np.column_stack(list(fields.values())), dtype=float)
        return cls(len(ends.first), i, j, tuple(fields), values, y[i, j])

    def loss(self, w: np.ndarray) -> tuple[float, np.ndarray]:
        design = self.values[:, : len(w)]
        matrix = np.full((self.n, self.n), -np.inf)
        z = design @ w
        matrix[self.i, self.j] = z
        predicted = Assignment.solve(matrix)
        delta = predicted.links[self.i, self.j] - self.target
        value = predicted.value - self.target @ z
        return float(value), delta @ design


def fit(examples: list[Example], *, include_route: bool) -> tuple[dict, dict]:
    keys = examples[0].columns
    if any(e.columns != keys for e in examples) or keys[-2:] != ("distance", "handoff"):
        raise ValueError("Variation in endpoint columns")
    if not include_route:
        keys = keys[:-2]

    def objective(v: np.ndarray) -> tuple[float, np.ndarray]:
        value = 0.5 * (v @ v)
        gradient = v.copy()
        for e in examples:
            loss, grad = e.loss(v)
            # Each session contributes the mean over its two layouts.
            value += loss / len(LAYOUT)
            gradient += grad / len(LAYOUT)
        return float(value), gradient

    w = np.zeros(len(keys))
    w[0] = -np.log(np.mean([e.n for e in examples]))
    optimized = minimize(
        objective, w, method="L-BFGS-B", jac=True, options=dict(maxiter=500, maxcor=30, ftol=1e-10)
    )
    if not optimized.success:
        raise ValueError(f"Assignment fit failed {optimized.message}")
    params = dict(zip(keys, optimized.x.tolist(), strict=True))
    return params, dict(steps=optimized.nit, loss=float(optimized.fun), penalty=1.0)


def train(out: Path) -> None:
    sessions = SPLITS["fit"]
    versions = {detector_kind(s, LAYOUT["seven"]) for s in sessions}
    if len(versions) != 1:
        raise ValueError("Inconsistent detectors")
    samples = []
    counts = {}
    for s in sessions:
        other = tuple(k for k in sessions if k != s)
        for layout in LAYOUT:
            d = Dataset.read(s, layout, vision=False)
            item = Example.make(d.x, d.ids, fit_routes(layout, other))
            samples.append(item)
            stats = dict(
                tracks=item.n,
                pairs=len(item.i),
                positive_edges=int((item.target > 0).sum()),
                mass=float(item.target.sum()),
            )
            counts[f"{s}_{layout}"] = stats
            print("Ready", s, layout, stats, flush=True)
    weights, diagnostic = fit(samples, include_route=True)
    print("Route", diagnostic, weights, flush=True)
    generic, control = fit(samples, include_route=False)
    print("No route", control, generic, flush=True)
    store_json(
        out / "bridge.json",
        dict(
            detector=versions.pop(),
            training=list(sessions),
            samples=counts,
            fit=diagnostic,
            generic_fit=control,
            generic=Model(generic, None).export(),
            layouts={
                layout: Model(weights, fit_routes(layout, sessions)).export() for layout in LAYOUT
            },
        ),
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=WORK / "bridge")
    a = p.parse_args()
    with threadpool_limits(limits=1):
        train(a.out)


if __name__ == "__main__":
    main()
