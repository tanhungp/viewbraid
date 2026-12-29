"""Conditional choice with a null state and co-visible source measurements."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from mtmc.appearance import matrix
from mtmc.competition import alternatives, view_groups
from mtmc.diffusion import Settings
from mtmc.scene import SEVEN
from mtmc.search import detector_kind

from .corpus import SPLITS
from .diffusion import folds
from .train import Dataset


def matches(ids: np.ndarray, target: int, slot: int | None) -> np.ndarray:
    """Supervise additional identities at training time only."""
    if slot is None:
        return ids == target
    peer = ids[slot]
    return (ids == peer) & (peer >= 0) & (peer != target)


@dataclass
class Choices:
    values: np.ndarray
    start: np.ndarray
    groups: np.ndarray
    hit: np.ndarray

    @classmethod
    def make(cls, x: np.ndarray, y: np.ndarray, view: np.ndarray) -> "Choices":
        if len(x) != len(y) or len(view) != len(y) or not len(x) or np.any(np.diff(view) < 0):
            raise ValueError("Expected ordered, aligned destination views")
        start = np.r_[0, 1 + np.flatnonzero(np.diff(view))]
        if (np.add.reduceat(y.astype(int), start) > 1).any():
            raise ValueError("At most one true match per destination view")
        group = np.repeat(np.arange(len(start)), np.diff(np.r_[start, len(x)]))
        return cls(x.astype(float), start, group, np.asarray(y, bool))

    def loss(self, w: np.ndarray, ridge: float) -> tuple[float, np.ndarray]:
        logits = self.values @ w
        mx = np.maximum(0, np.maximum.reduceat(logits, self.start))
        scaled = np.exp(logits - mx[self.groups])
        z = np.exp(-mx) + np.add.reduceat(scaled, self.start)
        loss = np.sum(mx + np.log(z)) - np.sum(logits[self.hit]) + 0.5 * ridge * float(w @ w)
        grad = (scaled / z[self.groups] - self.hit) @ self.values + ridge * w
        return float(loss), grad


def training_set() -> tuple[tuple[str, ...], Choices]:
    data = [Dataset.read(s, "seven", vision=False) for s in SPLITS["fit"]]
    rows, truth, views = [], [], []
    names: tuple[str, ...] = ()
    offset = 0
    for d, net in folds(data, Settings()):
        group = view_groups(d.x.time, d.x.cam)
        for pid, probe in d.probes():
            take = d.x.time != probe.seed.t
            for slot, fields in alternatives(net, probe):
                if names and tuple(fields) != names:
                    raise ValueError("Inconsistent alternative features")
                names = tuple(fields)
                rows.append(matrix(fields)[take])
                truth.append(matches(d.ids, pid, slot)[take])
                views.append(group[take] + offset)
                offset += int(group.max()) + 1
        print("Choice rows through", d.recording, len(rows), flush=True)
    return names, Choices.make(np.concatenate(rows), np.concatenate(truth), np.concatenate(views))


def train(detector: str) -> dict:
    if any(detector_kind(s, SEVEN) != detector for s in SPLITS["fit"]):
        raise ValueError("Wrong training detector")
    names, task = training_set()
    print("Choice training", task.values.shape, "groups", len(task.start), flush=True)
    ridge = 10.0
    fit = minimize(
        task.loss,
        np.zeros(len(names)),
        args=(ridge,),
        method="L-BFGS-B",
        jac=True,
        options=dict(maxiter=500, ftol=1e-11, maxcor=30),
    )
    if not fit.success:
        raise ValueError(f"Choice fit failed: {fit.message}")
    return dict(
        detector=detector,
        training=list(SPLITS["fit"]),
        weights=dict(zip(names, fit.x.tolist(), strict=True)),
        fit=dict(
            loss=float(fit.fun),
            ridge=ridge,
            steps=fit.nit,
            candidates=len(task.hit),
            matched=int(task.hit.sum()),
            groups=len(task.start),
        ),
    )
