"""Next-camera diagnostic with a labelled departure, evaluated once per physical label transition."""

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax
from threadpoolctl import threadpool_limits

from mtmc.download import R
from mtmc.handoff import CUES, Forecast, design, encoded, route_classes, split_weights
from mtmc.runtime import LAYOUT, WORK, store_json

from .corpus import SPLITS
from .study import PANELS

PENALTIES = (0.25, 1.0, 4.0, 16.0, 64.0)


@dataclass
class Event:
    session: str
    person: int
    lag: int
    changed: bool
    sources: np.ndarray
    x: np.ndarray
    target: np.ndarray


def trace(
    s: str,
    person: int,
    history: dict[int, dict[int, np.ndarray]],
    cameras: tuple[int, ...],
    reverse: bool,
) -> list[Event]:
    """Skip overlapping continuous sightings. Retain all gaps and immediate disjoint moves."""
    events = []
    times = sorted(history, reverse=reverse)
    for a, b in zip(times[:-1], times[1:], strict=True):
        lag = abs(b - a)
        first, last = history[a], history[b]
        changed = first.keys().isdisjoint(last.keys())
        if lag == 1 and not changed:
            continue
        sources = np.array(sorted(first))
        earlier = history.get(a + (1 if reverse else -1), {})
        current = np.asarray([first[c] for c in sources])
        previous = np.asarray([earlier.get(c, np.full(4, np.nan)) for c in sources])
        x = design(current, previous, np.full(len(sources), lag))
        target = np.array([float(c in last) for c in cameras])
        events.append(Event(s, person, lag, changed, sources, x, target / target.sum()))
    return events


def events(s: str, layout: str, *, reverse: bool = False) -> tuple[list[Event], int]:
    cams = LAYOUT[layout]
    length = None
    streams = {}
    for c in cams:
        with np.load(R / f"{s}_{c}.obs.npz", allow_pickle=False) as source:
            n = int(source["n"])
            length = n if length is None else min(length, n)
            streams[c] = source["labels"]
    assert length is not None
    histories: dict[int, dict[int, dict[int, np.ndarray]]] = defaultdict(lambda: defaultdict(dict))
    for c, data in streams.items():
        for tick, person, *box in data:
            if tick >= length:
                continue
            observations = histories[int(person)][int(tick)]
            if c in observations:
                raise ValueError("More than one reference box for a person in the same view")
            observations[c] = np.asarray(box)
    rows = []
    for person, history in sorted(histories.items()):
        rows.extend(trace(s, person, history, cams, reverse))
    return rows, len(histories)


@dataclass
class Choice:
    cameras: tuple[int, ...]
    mode: str
    source: np.ndarray
    target: np.ndarray
    weight: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    design: np.ndarray
    route: np.ndarray
    size: int

    @classmethod
    def make(cls, rows: list[Event], cameras: tuple[int, ...], mode: str) -> "Choice":
        if not rows or any(e.session not in SPLITS["fit"] for e in rows):
            raise ValueError("Only complete training sessions may fit camera transfers")
        source = np.concatenate([r.sources for r in rows])
        indices = (source[:, None] == np.asarray(cameras)).argmax(1)
        counts = [len(r.sources) for r in rows]
        weight = 1.0 / np.repeat(counts, counts)
        target = np.repeat(np.stack([r.target for r in rows]), counts, axis=0)
        x = encoded(np.concatenate([r.x for r in rows]), mode)
        mean = np.average(x, weights=weight, axis=0)
        scale = np.sqrt(np.average((x - mean) ** 2, weights=weight, axis=0))
        scale[scale == 0] = 1
        z = np.column_stack((np.ones(len(source)), (x - mean) / scale))
        route = route_classes(cameras)
        k = len(cameras)
        size = k
        if mode != "frequency":
            size += int(route.max()) + 1
        if mode not in ("frequency", "distance"):
            size += k * k * z.shape[1]
        return cls(cameras, mode, indices, target, weight, mean, scale, z, route, size)

    def loss(self, v: np.ndarray, penalty: float) -> tuple[float, np.ndarray]:
        k = len(self.cameras)
        nr = int(self.route.max()) + 1
        bias, geometry, pairs = split_weights(v, k, nr, self.mode)
        lookup = self.route[self.source]
        logits = bias + geometry[lookup]
        if pairs.shape[2]:
            logits += np.einsum("ijk,ik->ij", pairs[self.source], self.design)
        logp = log_softmax(logits, axis=1)
        value = -self.weight @ ((logp * self.target).sum(1)) + 0.5 * penalty * (v @ v)
        d = self.weight[:, None] * (np.exp(logp) - self.target)
        gradient = [d.sum(0)]
        if self.mode != "frequency":
            gradient.append(np.bincount(lookup.ravel(), weights=d.ravel(), minlength=nr))
        if pairs.shape[2]:
            gradient.append(
                np.stack(
                    [d[self.source == j].T @ self.design[self.source == j] for j in range(k)]
                ).ravel()
            )
        return float(value), np.concatenate(gradient) + penalty * v

    def fit(self, penalty: float) -> Forecast:
        out = minimize(
            self.loss,
            np.zeros(self.size),
            args=(penalty,),
            jac=True,
            method="L-BFGS-B",
            options=dict(ftol=1e-11, maxiter=500, maxcor=30),
        )
        if not out.success:
            raise ValueError(f"Unsuccessful route fit {out.message}")
        return Forecast(self.cameras, self.mode, out.x, self.mean, self.scale)


def predict(model: Forecast, rows: list[Event]) -> np.ndarray:
    prob = model.predict(
        np.concatenate([e.sources for e in rows]), np.concatenate([e.x for e in rows])
    )
    lengths = np.array([len(e.sources) for e in rows])
    offsets = np.cumsum(lengths) - lengths
    return np.add.reduceat(prob, offsets, axis=0) / lengths[:, None]


def nll(target: np.ndarray, p: np.ndarray) -> float:
    return float(-np.sum(target * np.log(np.maximum(p, np.finfo(float).tiny)), axis=1).mean())


def fit(layout: str, *, reverse: bool = False) -> dict:
    sessions = SPLITS["fit"]
    corpus = {s: events(s, layout, reverse=reverse)[0] for s in sessions}
    cameras = LAYOUT[layout]
    models = {}
    for mode in CUES:
        loss = np.zeros(len(PENALTIES))
        for s in sessions:
            train = [e for key, rows in corpus.items() if key != s for e in rows]
            valid = corpus[s]
            task = Choice.make(train, cameras, mode)
            y = np.stack([e.target for e in valid])
            for i, lam in enumerate(PENALTIES):
                loss[i] += nll(y, predict(task.fit(lam), valid)) / len(sessions)
        penalty = PENALTIES[int(loss.argmin())]
        full = Choice.make([e for rows in corpus.values() for e in rows], cameras, mode)
        models[mode] = dict(
            parameter=full.fit(penalty).export(), penalty=penalty, cv_nll=loss.tolist()
        )
    return dict(
        layout=layout,
        training=list(sessions),
        reverse=reverse,
        penalties=list(PENALTIES),
        events={s: len(r) for s, r in corpus.items()},
        models=models,
    )


def credit(p: np.ndarray, y: np.ndarray, k: int) -> np.ndarray:
    """Probability of at least one hit, breaking any ties at the boundary uniformly."""
    threshold = np.sort(p, axis=1)[:, -k, None]
    above = p > threshold
    tie = p == threshold
    hit = (above & (y > 0)).any(1)
    n = tie.sum(1)
    bad = (tie & (y == 0)).sum(1)
    missing = k - above.sum(1)
    failure = np.ones(len(p))
    for i in range(k):
        failure *= np.where(i < missing, (bad - i).clip(min=0) / np.maximum(1, n - i), 1)
    return np.where(hit, 1, 1 - failure)


def metrics(rows: list[Event], models: dict) -> dict:
    y = np.stack([e.target for e in rows])
    scores = {"uniform": np.full_like(y, 1 / y.shape[1])}
    for name, config in models.items():
        scores[name] = predict(Forecast.load(config["parameter"]), rows)
    lag = np.array([e.lag for e in rows])
    changed = np.array([e.changed for e in rows])
    people = np.array([e.person for e in rows])
    results = {}
    for label, mask in {
        "all": lag > 0,
        "direct": lag == 1,
        "gaps": lag > 1,
        "gap_change": (lag > 1) & changed,
        "gap_same": (lag > 1) & ~changed,
        "gap_two_plus": lag >= 3,
        "gap_ten_plus": lag >= 11,
        "multiple_sources": np.array([len(e.sources) > 1 for e in rows]),
    }.items():
        if not mask.any():
            continue
        outcomes = {}
        for name, s in scores.items():
            p = s[mask]
            target = y[mask]
            outcomes[name] = dict(
                top1_pct=100 * float(credit(p, target, 1).mean()),
                top2_pct=100 * float(credit(p, target, 2).mean()),
                nll=nll(target, p),
                brier=float(np.mean(np.sum((target - p) ** 2, axis=1))),
            )
        results[label] = dict(
            events=int(mask.sum()), participants=len(np.unique(people[mask])), scores=outcomes
        )
    return results


def evaluate(config: dict, sessions: tuple[str, ...]) -> dict:
    if config["training"] != list(SPLITS["fit"]) or config["reverse"]:
        raise ValueError("Expected forward models from fitting recordings")
    rows = []
    censored = 0
    for s in sessions:
        more, count = events(s, config["layout"])
        rows.extend(more)
        censored += count
    return dict(
        sessions=list(sessions), terminal_histories=censored, groups=metrics(rows, config["models"])
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("fit", "report", "package"))
    p.add_argument("--models", type=Path, default=WORK / "handoff")
    p.add_argument("--out", type=Path, default=WORK / "handoff-reports")
    p.add_argument("--panels", nargs="+", choices=tuple(PANELS))
    a = p.parse_args()
    if a.action == "package":
        payload = {}
        for layout in LAYOUT:
            fitted = json.loads((a.models / f"{layout}.json").read_text())
            if (
                fitted["reverse"]
                or fitted["training"] != list(SPLITS["fit"])
                or fitted["layout"] != layout
            ):
                raise ValueError("Use the forward handoff models trained on the fitting recordings")
            model = Forecast.load(fitted["models"]["location"]["parameter"])
            if model.cameras != LAYOUT[layout] or model.mode != "location":
                raise ValueError("Invalid forecast model")
            payload[layout] = model.export()
        store_json(a.out / "handoffs.json", dict(training=list(SPLITS["fit"]), layouts=payload))
        return
    if a.action == "report" and not a.panels:
        p.error("Specify evaluation panels")
    with threadpool_limits(limits=1):
        for layout in LAYOUT:
            path = a.models / f"{layout}.json"
            if a.action == "fit":
                for reverse in (False, True):
                    config = fit(layout, reverse=reverse)
                    store_json(a.models / f"{layout}-reverse.json" if reverse else path, config)
                    print("Fitted", layout, "reverse", reverse, config["events"], flush=True)
            else:
                for panel in a.panels:
                    data = evaluate(json.loads(path.read_text()), PANELS[panel])
                    store_json(a.out / f"{panel}_{layout}.json", data)
                    group = data["groups"]["all"]
                    print(
                        panel,
                        layout,
                        group["events"],
                        {k: round(v["top1_pct"], 2) for k, v in group["scores"].items()},
                        flush=True,
                    )


if __name__ == "__main__":
    main()
