"""A past-only control and its exact suffix-smoothed counterpart at report times."""

import numpy as np

from .chain import marginals, prefixes
from .graph import Graph
from .learn import predicted, scale
from .model_io import FrozenTrees
from .scene import Obs, Seed


def _slots(o: Obs) -> Obs:
    # The old gap-to-runner-up feature has a special case for single-column arrays.
    # Keep its convention independent of the number of people in any future frame.
    if o.shape[1] >= 2:
        return o
    return Obs(
        *(
            np.pad(v, [(0, 0), (0, 2 - o.shape[1])] + [(0, 0)] * (v.ndim - 2))
            for v in (o.cam, o.box, o.conf, o.feat, o.col)
        )
    )


def forward_scores(
    graph: Graph, seed: Seed, model: FrozenTrees, *, smooth: bool = False
) -> dict[str, np.ndarray]:
    """Use only the selected appearance, each current report and previous transitions.

    The optional backward pass answers a different question on identical potentials.
    No 10 Hz tracks, gallery refresh, reference augmentation or scene means enter here.
    """
    o = graph.o
    time, edges, origin = graph.half(seed, 1)
    result = {"filter": np.full(o.shape, -1e6)}
    if smooth:
        result["smoother"] = np.full(o.shape, -1e6)
    if not len(time):
        return result
    cols = o.shape[1]
    observation = _slots(o.slice(time))
    unary = scale(predicted(model, observation, seed), 2.5)[:, :cols]
    if smooth:
        filtered, smoothed = marginals(unary, edges, origin)
        result["smoother"][time] = smoothed
    else:
        alpha, total = prefixes(unary, edges, origin)
        filtered = np.exp(np.minimum(0.0, alpha - total[1:, None]))
    result["filter"][time] = filtered
    return result
