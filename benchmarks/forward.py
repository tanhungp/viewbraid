"""Forward-only comparisons. The real-time control is a prefix-invariant replay."""

from collections.abc import Sequence

import numpy as np

from mtmc.benchmark import Trial, trial_output
from mtmc.evaluate import compare, stats
from mtmc.filtering import forward_scores
from mtmc.graph import Graph
from mtmc.model_io import FrozenTrees
from mtmc.scene import Obs, Scene
from mtmc.trajectory import METHODS as DIFFUSION_METHODS

from .metrics import Case, Cutoffs, calibrate, costs, decisions


def attach_forward(
    sc: Scene, trial: Trial, graph: Graph, model: FrozenTrees, case: Case, *, check: bool = False
) -> None:
    seed = trial.seed
    later = np.arange(sc.T) > seed.t
    scores = forward_scores(graph, seed, model, smooth=True)
    if check and later.sum() >= 2:
        # Rebuild just the prefix, with the candidate width it actually needed at the time.
        end = seed.t + 1 + int(later.sum()) // 2
        o = graph.o
        width = max(1, int(o.good[:end].sum(1).max()))
        prefix: Obs = o.slice((slice(None, end), slice(None, width)))
        g = Graph(prefix, graph.cams, table=graph.tbl)
        partial = forward_scores(g, seed, model)["filter"]
        np.testing.assert_allclose(partial, scores["filter"][:end, :width], rtol=1e-5, atol=1e-6)
    # No graded outcome before the seed, even if an earlier frame contains people.
    mask = sc.obs.good & later[:, None]
    outcome = trial_output(sc, trial, scores, mask)
    for name in scores:
        case[name] = outcome[name]
        _, _, idx, rival = outcome[name]
        ids = sc.who[np.arange(sc.T), idx.astype(int)]
        case["rival_" + name] = np.where(rival > 0, ids, -1)


def after(q: Case) -> Case:
    truth = q["truth"].copy()
    truth[0] &= np.arange(truth.shape[1]) > q["meta"][2]
    return dict(q, truth=truth)


def fit(rows: Sequence[Case]) -> Cutoffs:
    return calibrate([after(q) for q in rows], ["filter", "smoother"])


def report(rows: Sequence[Case], cfg: Cutoffs) -> dict:
    qs = [after(q) for q in rows]
    result = {}
    for method in ("cosine", "filter", "smoother", "gallery10", "association", *DIFFUSION_METHODS):
        if method not in cfg:
            continue
        cut = cfg[method]
        masks = [decisions(q, method, cut["balanced"]) for q in qs]
        result[method] = dict(
            all=stats(qs, method, cut),
            policy=costs(qs, method, masks),
            paired_vs_filter=compare(qs, "filter", method),
        )
    return result
