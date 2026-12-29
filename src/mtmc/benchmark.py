"""Training, cross-fitting and held-out replay. No video frames are written to results."""

import json
from dataclasses import dataclass

import numpy as np

from .draws import get_clicks
from .graph import route_table
from .learn import features
from .model_io import export
from .protocol import selections
from .runtime import LAYOUT, WORK, build_index, fit_appearance, store_json
from .scene import Seed
from .scoring import FINAL, METHODS, propose_review, reranker, rescore_confirmed, top


@dataclass
class Trial:
    group: str
    pid: int
    seed: Seed
    frame: int
    selectable: bool = True


def trial_set(sc):
    for kind, p, seed, ok in selections(sc):
        if kind == "first":
            continue
        yield Trial(
            "midpoint" if kind == "mid" else "click",
            int(p),
            seed,
            int(30 * seed.t + 1),
            ok,
        )
    for kind, p, f, a, _ in get_clicks(sc.s):
        if a.t >= sc.T:
            raise ValueError("Draw beyond common clock")
        if kind == "rough":
            yield Trial("draw", p, a, f)


def threshold(rank, score, visible):
    """Select a frozen cutoff for correct, reviewed first choices over all time."""
    ok = np.isfinite(score) & (score > -1.0e5)
    ix = np.flatnonzero(ok)
    if not len(ix):
        return dict(balanced=2.0, strict=2.0)
    ix = ix[np.argsort(-score[ix], kind="stable")]
    right = (rank[ix] == 1).cumsum()
    n = 1 + np.arange(len(ix))
    last = np.r_[np.diff(score[ix]) != 0, True]
    f = 2 * right / (n + visible.sum())
    j = np.argmax(np.where(last, f, -1))
    strict = np.flatnonzero(last & (right / n >= 0.90) & (n >= 30))
    return dict(
        balanced=float(score[ix[j]]),
        strict=float(score[ix[strict[-1]]]) if len(strict) else 2.0,
        dev_f1=float(f[j]),
        dev_queries_visible=int(visible.sum()),
    )


def fit_models():
    """Cross-fit the 020 re-ranker by person. Only 000 and 004 inform the base."""
    appearance = fit_appearance()
    sc, index = build_index("020", "four", appearance)
    trials = [q for q in trial_set(sc) if q.selectable]
    # Export at fixed paths below the local private cache before packaging.
    output = WORK / "models"
    a = trials[0].seed
    export(appearance, output / "appearance.npz", features(sc.obs, a)[sc.obs.good])
    for name, cams in LAYOUT.items():
        np.savez_compressed(
            output / f"routes_{name}.npz",
            table=route_table(("000", "004"), tuple(cams)),
            cameras=cams,
        )
    X = []
    Y = []
    owner = []
    spans = []
    people = sorted({q.pid for q in trials})
    np.random.default_rng(9905).shuffle(people)
    fold = {p: i % 4 for i, p in enumerate(people)}
    offset = 0
    for i, q in enumerate(trials):
        if i % 10 == 0:
            print("Development search", i, len(trials), flush=True)
        e = index.evidence(q.seed, q.frame)
        x = e.tensor[e.active]
        y = sc.who[e.active] == q.pid
        X.append(x)
        Y.append(y)
        owner.append(np.full(len(y), fold[q.pid], int))
        spans.append((q, offset, offset + len(x)))
        offset += len(x)
    x = np.concatenate(X)
    y = np.concatenate(Y)
    fs = np.concatenate(owner)
    del X, Y, owner
    oof = np.zeros(len(y))
    for k in range(4):
        train = fs != k
        model = reranker().fit(x[train], y[train])
        oof[~train] = model.predict_proba(x[~train])[:, 1]
        print("OOF", k, "queries", sum(1 for q in trials if fold[q.pid] == k), flush=True)
    # Reconstruct each trial on the same candidate mask, including empty seconds.
    from .scoring import COLUMNS

    pieces: dict[str, list[np.ndarray]] = {m: [] for m in METHODS}
    for q, start, end in spans:
        good = sc.obs.good.copy()
        good[q.seed.t] = False
        keep = np.arange(sc.T) != q.seed.t
        for method in METHODS:
            u = np.zeros(good.shape)
            col = COLUMNS.index("consensus" if method == FINAL else method)
            values = x[start:end, col]
            if method == FINAL:
                values = 0.85 * oof[start:end] + 0.15 * values
            u[good] = values
            ix, confidence = top(u, good)
            hit = (sc.who[np.arange(sc.T), ix[:, 0]] == q.pid) & (ix[:, 0] >= 0)
            pieces[method].append(np.column_stack([hit, confidence, sc.truth(q.pid).any(1)])[keep])
    cfg = {m: threshold(*np.concatenate(rows).T) for m, rows in pieces.items()}
    store_json(output / "cutoffs.json", cfg)
    model = reranker().fit(x, y)
    export(model, output / "reranker.npz", x)
    store_json(
        output / "development.json",
        dict(
            person_keys=len(people),
            queries=len(trials),
            candidates=len(y),
            fold_sizes=[sum(fold[p] == k for p in people) for k in range(4)],
        ),
    )
    print("Fitted", len(y), "development rows", flush=True)
    return appearance, model, cfg


def trial_output(sc, q, scores, valid):
    # Labels enter only here after scoring for retrospective evaluation.
    t = np.arange(sc.T)
    views = sc.truth(q.pid)
    hit_any = (sc.who == q.pid).any(1)
    active = t != q.seed.t
    d = {
        "meta": np.array([q.pid, q.frame, q.seed.t, q.seed.c, q.selectable], int),
        "box": q.seed.box,
        "truth": np.stack([active, views.any(1), hit_any, views.any(1) & ~views[:, q.seed.c]]),
    }
    for name, z in scores.items():
        ix, conf = top(z, valid)
        hit = (ix >= 0) & (np.take_along_axis(sc.who, ix, axis=1) == q.pid)
        rank = np.where(hit.any(1), 1 + hit.argmax(1), 99)
        rival = (ix[:, 0] >= 0) & (sc.who[t, ix[:, 0]] >= 0) & (sc.who[t, ix[:, 0]] != q.pid)
        d[name] = np.stack([rank, conf, ix[:, 0], rival])
        if name == FINAL:
            d["offers"] = ix
    return d


def apply_review(sc, index, model, q, trial, scores, e):
    # Simulator: select one ambiguous timestamp WITHOUT labels, then let a
    # perfect reviewer confirm a listed candidate or decline. Never auto-relabel.
    t = propose_review(scores, e.active, q.seed.t)
    confirmed = False
    z = scores[FINAL]
    if t is not None:
        choices = trial["offers"][t]
        valid = [j for j in choices if j >= 0 and sc.who[t, j] == q.pid]
        if valid:
            confirmed = True
            z = rescore_confirmed(index, model, scores, e.active, t, valid[0])
    trial["review_status"] = np.array([-1 if t is None else t, int(confirmed)])
    trial["assisted"] = trial_output(sc, q, {"assisted": z}, e.active)["assisted"]


def evaluate_day(s, layout, appearance, model, review=True):
    if s == "020" or s == "004":
        raise ValueError("Development data cannot be evaluated as test")
    sc, index = build_index(s, layout, appearance)
    path = WORK / f"{s}_{layout}"
    path.mkdir(parents=True, exist_ok=True)
    manifest = []
    episodes = list(trial_set(sc))
    for i, q in enumerate(episodes):
        if i % 10 == 0:
            print("Held-out", s, layout, i, len(episodes), flush=True)
        e = index.evidence(q.seed, q.frame)
        scores = e.rank(model)
        d = trial_output(sc, q, scores, e.active)
        if review and q.group == "draw":
            apply_review(sc, index, model, q, d, scores, e)
        out = path / f"{i:04d}.npz"
        np.savez_compressed(out, **d)
        manifest.append([q.group, out.name])
    store_json(path / "trials.json", manifest)
    print("Complete", s, layout, len(episodes), flush=True)


def recordings(s, layout):
    path = WORK / f"{s}_{layout}"
    for group, file in json.loads((path / "trials.json").read_text()):
        with np.load(path / file, allow_pickle=False) as trial:
            yield group, {k: trial[k] for k in trial.files}
