"""Optional second probe. Question selection and pooling never receive reference labels."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, logit

from .appearance import Probe
from .confidence import STATES
from .retrieval import Prepared
from .scene import Seed
from .scoring import top


@dataclass(frozen=True)
class Offer:
    tick: int
    slots: tuple[int, ...]


def propose(
    scores: np.ndarray,
    active: np.ndarray,
    posterior: np.ndarray,
    *,
    random: np.random.Generator | None = None,
) -> Offer | None:
    """Choose one report with a suggestion. The random control uses the same population."""
    times = np.flatnonzero(active.any(axis=1))
    if not len(times):
        return None
    if random is None:
        tick = int(times[posterior[times, STATES.index("other_eligible")].argmax()])
    else:
        tick = int(random.choice(times))
    slots = top(scores, active)[0][tick]
    return Offer(tick, tuple(int(j) for j in slots if j >= 0))


def combine(first: np.ndarray, second: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """A logarithmic opinion pool with equal weights on the two views."""
    if first.shape != second.shape or first.shape != valid.shape:
        raise ValueError("Expected two scores on the same candidate set")
    eps = np.finfo(float).eps
    a, b = first[valid].astype(float), second[valid].astype(float)
    if not (np.all((a >= 0) & (a <= 1)) and np.all((b >= 0) & (b <= 1))):
        raise ValueError("Expected bounded candidate evidence")
    z = (logit(a.clip(eps, 1 - eps)) + logit(b.clip(eps, 1 - eps))) * 0.5
    values = np.full(valid.shape, -1e6)
    values[valid] = expit(z)
    return values


def second_probe(index: Prepared, offer: Offer, slot: int) -> np.ndarray:
    """Restart on an explicitly chosen displayed measurement. Do not update the first query."""
    obs = index.obs
    t = offer.tick
    if not (
        0 <= t < obs.shape[0]
        and 0 <= slot < obs.shape[1]
        and slot in offer.slots
        and obs.good[t, slot]
    ):
        raise ValueError("The selected measurement was not offered")
    seed = Seed(t, int(obs.cam[t, slot]), obs.box[t, slot], obs.feat[t, slot], obs.col[t, slot])
    return index.rank(Probe(seed, 30 * t + 1))
