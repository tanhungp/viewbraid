"""Decode whole histories separately from the per-second ranking experiment.

One objective, two displays. The top K maximise the exact path score. The
alternatives use repeated Viterbi with a penalty on duplicating decisions.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.special import logit

from .benchmark import recordings
from .chain import NEG, complete_paths
from .draws import get_clicks
from .evaluate import PANELS, pct
from .model_io import MODELS
from .runtime import LAYOUT, WORK, store_json
from .scene import Scene
from .scoring import FINAL, top
from .search import frozen_index


class SoftEdges:
    """Attenuate the second use of continuity in an already contextual score."""

    def __init__(self, graph):
        self.graph = graph

    def half(self, seed, sign):
        ts, e, c = self.graph.half(seed, sign)
        return ts, 0.35 * e, 0.35 * c


def paths(index, seed, valid, scores, threshold, k=5):
    if not 0 < threshold < 1:
        raise ValueError("A balanced R2 cutoff strictly inside (0,1) is required")
    value = logit(np.clip(scores, 0.001, 0.999)) - logit(threshold)
    unary = np.where(valid, value, NEG)
    exact, alternatives, objective = complete_paths(SoftEdges(index.graph), seed, unary, k)
    assert np.all(np.diff(objective) <= 1e-6)
    return exact, alternatives, objective


def describe(o, exact, alternative, obj):
    def one(route):
        return [
            None if j < 0 else dict(camera=int(o.cam[t, j]), xyxy=o.box[t, j].astype(int).tolist())
            for t, j in enumerate(route)
        ]

    return dict(
        policy="balanced",
        objective="contextual log odds plus 0.35 times continuity",
        exact=[dict(score=float(s), timeline=one(p)) for p, s in zip(exact, obj) if s > NEG / 2],
        diverse=[one(p) for p in alternative],
    )


def outcomes(routes, who, person, active, visible, k):
    """One oracle winner per *entire* search. Rank by F1 over known and hidden times."""
    r = routes[:k]
    assert np.all(r[:, ~active] < 0)
    ok = (r >= 0) & active
    hits = ok & (who[np.arange(len(active)), r] == person)
    n = (active & visible).sum()
    ha = hits.sum(1)
    returned = ok.sum(1)
    f = 2 * ha / np.maximum(1, n + returned)
    chosen = np.argmax(f)
    return dict(
        queries=1,
        elapsed=int(active.sum()),
        visible=int(n),
        top_correct=int(ha[chosen]),
        returned=int(returned[chosen]),
        best_visible=int(ha.max()),
        any_tick=int(hits.any(0).sum()),
        every_second=int(ha[chosen] == n and returned[chosen] == n),
        unique=int(len(np.unique(r, axis=0))),
        changed_slots=int(np.any(r != r[:1], axis=0).sum()),
        winner_f1_sum=float(f[chosen]),
    )


def counts_for_day(s, layout, models=MODELS):
    index, model, cfg = frozen_index(s, layout, models)
    sc = Scene(s, LAYOUT[layout])
    for attr in ("cam", "box", "conf", "feat", "col"):
        np.testing.assert_array_equal(getattr(index.o, attr), getattr(sc.obs, attr))
    trials = {
        (int(r["meta"][0]), int(r["meta"][1])): r for g, r in recordings(s, layout) if g == "draw"
    }
    total: dict[str, Counter[str]] = {
        f"{method}_{k}": Counter() for method in ("exact", "diverse") for k in (1, 3, 5)
    }
    for kind, p, frame, seed, _ in get_clicks(s):
        if kind != "rough":
            continue
        q = trials.pop((p, frame))
        e = index.evidence(seed, frame)
        score = e.rank(model)[FINAL]
        ix, conf = top(score, e.active)
        np.testing.assert_array_equal(ix, q["offers"])
        np.testing.assert_allclose(conf, q[FINAL][1], rtol=1e-6, atol=1e-7)
        exact, diverse, _ = paths(index, seed, e.active, score, cfg[FINAL]["balanced"])
        active, visible = q["truth"][:2]
        for label, order in (("exact", exact), ("diverse", diverse)):
            for k in (1, 3, 5):
                total[f"{label}_{k}"].update(outcomes(order, sc.who, p, active, visible, k))
        if len(trials) % 8 == 0:
            print("Paths", s, layout, "remaining", len(trials), flush=True)
    assert not trials
    store_json(WORK / f"{s}_{layout}" / "path_counts.json", total)
    return total


def aggregate(out, panels=PANELS):
    data: dict[str, dict[str, dict]] = {}
    for name, jobs in panels.items():
        counts: dict[str, Counter[str]] = {}
        for s, layout in jobs:
            for label, row in json.loads(
                (WORK / f"{s}_{layout}" / "path_counts.json").read_text()
            ).items():
                counts.setdefault(label, Counter()).update(row)
        data[name] = {}
        for label, x in counts.items():
            data[name][label] = dict(
                **x,
                mean_best_f1_pct=round(100 * x["winner_f1_sum"] / x["queries"], 3),
                precision_pct=pct(x["top_correct"], x["returned"]),
                visible_hit_pct=pct(x["top_correct"], x["visible"]),
                best_visible_pct=pct(x["best_visible"], x["visible"]),
                any_path_per_tick_pct=pct(x["any_tick"], x["visible"]),
                elapsed_disagreement_pct=pct(x["changed_slots"], x["elapsed"]),
            )
    store_json(out / "paths.json", data)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", type=Path, default=MODELS)
    ap.add_argument("--out", type=Path, default=WORK / "results")
    a = ap.parse_args()
    for jobs in PANELS.values():
        for s, layout in jobs:
            counts_for_day(s, layout, a.models)
    aggregate(a.out)
