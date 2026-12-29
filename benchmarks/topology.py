"""Estimate camera-pair associations only on the recorded training partition."""

from collections import defaultdict
from functools import lru_cache

import numpy as np

from mtmc.ann import annotations
from mtmc.graph import L, center, grid
from mtmc.topology import SHAPE, Topology

from .corpus import CAMERAS, SPLITS


@lru_cache(maxsize=4)
def training_counts(s: str, *, shifted: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Use all positive and competing cross-camera co-occurrences, including lag zero."""
    if s not in SPLITS["fit"]:
        raise ValueError("Topology fit requires training sessions")
    groups: dict[int, list[tuple[int, int, int, int]]] = defaultdict(list)
    for cam in CAMERAS:
        # Sensitivity only. 000_1 has a filename stamp one second earlier than its peers.
        adjustment = -int(shifted and s == "000" and cam == 1)
        for frame, rows in annotations(s, cam).items():
            sec, rem = divmod(frame - 1, 30)
            if rem:
                continue
            for person, *box in rows:
                cell = int(grid(center(np.array(box))))
                groups[sec + adjustment].append((person, cam, cell // 6, cell % 6))
    trials = np.zeros(SHAPE, np.int32)
    successes = np.zeros_like(trials)
    array = {s: np.array(row).T for s, row in groups.items() if row}
    for t, (p, a, x, y) in array.items():
        for d in range(L + 1):
            if t + d not in array:
                continue
            q, b, u, v = array[t + d]
            i, j = np.nonzero(a[:, None] != b)
            index = (d, a[i], b[j], x[i], y[i], u[j], v[j])
            np.add.at(trials, index, 1)
            np.add.at(successes, index, p[i] == q[j])
    return successes, trials


def fit_topology(recordings: tuple[str, ...], *, shifted: bool = False) -> Topology:
    samples = [training_counts(s, shifted=shifted) for s in recordings]
    return Topology.estimate(*(np.sum(x, axis=0) for x in zip(*samples, strict=True)))
