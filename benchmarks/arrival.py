"""Post hoc first-return modelling on the training and earlier historical recordings only."""

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from mtmc.appearance import Features, Probe
from mtmc.arrival import VARIANTS, Forecast, denominators, predict, propagation_controls, visual
from mtmc.association import Estimator
from mtmc.benchmark import Trial
from mtmc.bridge import Endpoints, Routes, path_sums, repool
from mtmc.confidence import evidence
from mtmc.evaluate import compare
from mtmc.reliability import measurement_fields
from mtmc.runtime import store_json
from mtmc.scene import SEVEN, Scene
from mtmc.search import detector_kind

from . import policy
from .bridge import fit_routes
from .controls import graph_index
from .corpus import SPLITS
from .draw_features import draws
from .freeze import FROZEN, verify
from .metrics import Case, grade, summarize
from .study import PANELS, load_cases, summary_csv
from .train import Dataset

PANELS_HERE = ("development", "historical", "stress")
REFERENCES = ("gallery10", "listwise")
RANKINGS = (*VARIANTS, "arrival_local", "arrival_weighted", "arrival_local_weighted")


def subsequent(e: Endpoints, time: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """First strictly later measured report per labelled end. A negative value means censored."""
    out = np.full(len(e.first), -1)
    for key in np.unique(ids[ids >= 0]):
        sightings = np.unique(time[ids == key])
        selected = ids[e.last] == key
        out[selected] = np.r_[sightings, -1][
            np.searchsorted(sightings, e.end[selected], side="right")
        ]
    return out


@dataclass
class Risk:
    fields: tuple[str, ...]
    values: np.ndarray
    group: np.ndarray
    target: np.ndarray

    @classmethod
    def example(cls, x: Features, ids: np.ndarray, route: Routes) -> "Risk":
        e = Endpoints.build(x)
        after = subsequent(e, x.time, ids)
        end = np.where(after >= 0, after, x.time.max())
        i, j = np.nonzero(
            (ids[e.last, None] >= 0) & (e.end[:, None] < x.time) & (x.time <= end[:, None])
        )
        v = visual(x, e, i, j) | route.at_boxes(x.cam, x.box, x.box, e.last[i], j)
        group = np.unique(i * x.obs.shape[0] + x.time[j], return_inverse=True)[1]
        match = (ids[e.last[i]] == ids[j]) & (x.time[j] == after[i])
        mass = np.bincount(group, weights=match)
        y = match / np.maximum(mass[group], 1)
        np.testing.assert_allclose(y.sum(), (after >= 0).sum())
        return cls(tuple(v), np.column_stack(list(v.values())).astype(float), group, y)

    def loss(self, w: np.ndarray) -> tuple[float, np.ndarray]:
        a = self.values[:, : len(w)]
        logits = a @ w
        normal = denominators(self.group, logits, int(self.group.max()) + 1)
        posterior = np.exp(logits - normal[self.group])
        return float(normal.sum() - self.target @ logits), (posterior - self.target) @ a


def fit(samples: list[Risk], *, generic: bool) -> dict:
    keys = samples[0].fields
    if any(s.fields != keys for s in samples) or keys[-2:] != ("distance", "handoff"):
        raise ValueError("Unexpected arrival schema")
    if generic:
        keys = keys[:-2]

    def objective(w):
        value = 0.5 * float(w @ w)
        grad = w.copy()
        for s in samples:
            f, g = s.loss(w)
            value += f
            grad += g
        return value, grad

    opt = minimize(
        objective,
        np.zeros(len(keys)),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=500, ftol=1e-11, maxcor=30),
    )
    if not opt.success:
        raise ValueError(f"First-return fit failed: {opt.message}")
    return dict(
        weights=dict(zip(keys, opt.x.tolist(), strict=True)),
        iterations=opt.nit,
        penalized_loss=float(opt.fun),
        penalty=1.0,
    )


def train() -> dict:
    samples = []
    counts = {}
    for s in SPLITS["fit"]:
        session = Dataset.read(s, "seven", vision=False)
        routes = fit_routes("seven", tuple(k for k in SPLITS["fit"] if k != s))
        sample = Risk.example(session.x, session.ids, routes)
        counts[s] = dict(
            candidates=len(sample.group),
            groups=int(sample.group.max()) + 1,
            returns=round(float(sample.target.sum())),
        )
        samples.append(sample)
        print("Arrival fit inputs", s, counts[s], flush=True)
    return dict(
        training=list(SPLITS["fit"]),
        counts=counts,
        location=fit(samples, generic=False),
        generic=fit(samples, generic=True),
    )


def evaluate_links(
    e: Endpoints, time: np.ndarray, camera: np.ndarray, ids: np.ndarray, pred: Forecast
) -> dict:
    """Only the evaluator sees source identity, true next report or a valid reference match."""
    after = subsequent(e, time, ids)
    source = ids[e.last]
    observed = source >= 0
    later = after >= 0
    slots = pred.best

    def correct(j):
        return (j >= 0) & later[:, None] & (time[j] == after[:, None]) & (ids[j] == source[:, None])

    matches = correct(slots)
    top = matches[:, 0]
    offer = pred.probability > pred.absent
    fresh = correct(e.first[None, :]).any(1)
    observations = set(zip(ids, time, camera, strict=True))
    same = np.array([v in observations for v in zip(source, after, e.camera, strict=True)])
    groups = {}
    for key, keep in {
        "all": later,
        "fresh": fresh,
        "ongoing_only": later & ~fresh,
        "other_camera": later & ~same,
        "two_missing": after - e.end >= 3,
        "beyond_nine": after - e.end > 9,
    }.items():
        groups[key] = dict(
            ends=int(keep.sum()),
            top1=int((keep & top).sum()),
            top5=int((keep & matches.any(1)).sum()),
            claims=int((keep & offer).sum()),
            correct=int((keep & top & offer).sum()),
        )
    return dict(
        tracks=len(source),
        observed=int(observed.sum()),
        ungraded_links=int((~observed & offer).sum()),
        terminal=int((observed & ~later).sum()),
        terminal_links=int((observed & ~later & offer).sum()),
        brier=float(np.mean(((1 - pred.absent[observed]) - later[observed]) ** 2))
        if observed.any()
        else None,
        groups=groups,
    )


def score_session(
    s: str, root: Path, suffix: str, params: dict, routes: Routes
) -> tuple[list[Case], dict, dict]:
    if s not in {k for p in PANELS_HERE for k in PANELS[p]}:
        raise ValueError("An unplanned recording cannot enter this follow-up")
    print("Indexing for later measurements", s, flush=True)
    cfg, base = load_cases(root / ("study" + suffix), s, "seven")
    meta, bridge = load_cases(root / ("transport" + suffix), s, "seven")
    if cfg["settings"] != params["reference"] or detector_kind(s, SEVEN) != params["detector"]:
        raise ValueError("Model or measurement mismatch")
    models = FROZEN / ("models-rt" if suffix else "models-v1")
    rank, net, _ = graph_index(s, "seven", models, FROZEN / ("diff-models" + suffix))
    x = net.gallery.x
    ends = Endpoints.build(x)
    pred = predict(x, ends, routes, params["location"]["weights"], params["generic"]["weights"])
    sc = Scene(s, SEVEN)
    for key in ("cam", "box", "feat", "col", "conf"):
        np.testing.assert_array_equal(getattr(x.obs, key), getattr(sc.obs, key))
    checks = {}
    graphs = {}
    for key, forecast in pred.items():
        checks[key] = evaluate_links(ends, x.time, x.cam, sc.who[x.obs.good], forecast)
        original = meta["fragments"]["bridge"]
        result = checks[key]
        if (
            result["observed"] != original["observed"]
            or result["groups"]["all"]["ends"] != original["later_match"]
            or result["groups"]["fresh"]["ends"] != original["eligible"]
        ):
            raise ValueError("Different denominator from the original endpoint study")
        graphs[key] = repool(net, path_sums(ends.end, forecast.links, net.gallery.tracks))
        print(s, key, result["groups"]["all"], flush=True)
    validity = Estimator.load(FROZEN / ("validity" + suffix) / "measurement.npz")
    weights = validity.score(measurement_fields(x))[ends.last]
    extra = propagation_controls(ends, pred["arrival"], net.gallery.tracks, weights)
    graphs.update({k: repool(net, v) for k, v in extra.items()})
    labelled = sc.who[x.obs.good][ends.last] >= 0
    eligibility = {
        label: dict(
            count=int(keep.sum()),
            mean_probability=float(weights[keep].mean()) if keep.any() else None,
        )
        for label, keep in (("matched", labelled), ("unmatched", ~labelled))
    }
    seeds = [t for t in draws(s, vision=False) if t[2].t < sc.T]
    for (pid, frame, seed, _), q, old in zip(seeds, base, bridge, strict=True):
        probe = Probe(seed, frame)
        variants = graphs | {"listwise": net}
        scores = {k: x.expand(rank.ranker.score(g.fields(probe))) for k, g in variants.items()}
        result = grade(sc, Trial("draw", pid, seed, frame), scores)
        for item in (q, old):
            for key in ("box", "meta", "truth"):
                np.testing.assert_array_equal(item[key], result[key])
        np.testing.assert_array_equal(result["listwise"][[0, 2, 3]], q["listwise"][[0, 2, 3]])
        np.testing.assert_allclose(result["listwise"][1], q["listwise"][1], atol=1e-7)
        active = x.obs.good.copy()
        active[seed.t] = False
        for key in RANKINGS:
            q[key] = result[key]
            q["rival_" + key] = result["rival_" + key]
            q["evidence_" + key] = evidence(scores[key], active)
        for prefix in ("", "rival_", "evidence_"):
            q[prefix + "bridge"] = old[prefix + "bridge"]
    return base, checks, eligibility


def run(root: Path, detector: str, out: Path, panels: list[str], *, calibrate: bool) -> None:
    if set(panels) - set(PANELS_HERE):
        raise ValueError("Unexpected panel for the first-return study")
    suffix = "-rt" if detector == "rtdetr" else ""
    frozen = verify(FROZEN)

    def load(name):
        return json.loads((FROZEN / (name + suffix) / "seven.json").read_text())

    main = load("policies")
    bridge = load("transport")
    previous = json.loads((FROZEN / ("bridge" + suffix) / "bridge.json").read_text())
    routes = Routes.load(previous["layouts"]["seven"]["routes"])
    model_dir = root / ("arrival" + suffix)
    model_file = model_dir / "model.json"
    if calibrate:
        if panels:
            raise ValueError("The fit and operating point use training and development only")
        if any(detector_kind(s, SEVEN) != previous["detector"] for s in SPLITS["fit"]):
            raise ValueError("Wrong camera measurements for fitting")
        params = dict(
            **train(),
            reference=main["settings"],
            detector=previous["detector"],
            frozen=frozen["sha256"],
        )
        panels = ["development"]
    else:
        params = json.loads(model_file.read_text())
        if not panels or "development" in panels or params["frozen"] != frozen["sha256"]:
            raise ValueError("Use the fitted model for historical and stress comparisons")
    for panel in panels:
        rows = []
        endpoints = {}
        sources = {}
        for s in PANELS[panel]:
            q, endpoints[s], sources[s] = score_session(s, root, suffix, params, routes)
            rows.extend(q)
        if calibrate:
            params["decision"] = policy.fit(rows, RANKINGS, {})
            store_json(model_file, params)
        else:
            policy.apply(rows, RANKINGS, params["decision"]["confidence"])
        policy.apply(rows, REFERENCES, main["confidence"])
        policy.apply(rows, ["bridge"], bridge["confidence"])
        cuts = {k: main["cutoffs"][k] for k in REFERENCES}
        cuts["bridge"] = bridge["cutoffs"]["bridge"]
        cuts.update(params["decision"]["cutoffs"])
        result = dict(
            methods=summarize(rows, cuts),
            endpoints=endpoints,
            source_validity=sources,
            comparisons={k: compare(rows, k, "arrival") for k in cuts if k != "arrival"},
        )
        if calibrate:
            result["parameters"] = params
        store_json(out / f"{panel}_seven.json", result)
        summary_csv(out / f"{panel}_seven.csv", result)
        print(
            panel, {k: item["all"]["top1_pct"] for k, item in result["methods"].items()}, flush=True
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("fit", "report"))
    p.add_argument("--root", type=Path, default=Path(".local"))
    p.add_argument("--out", type=Path)
    p.add_argument("--detector", choices=("intel", "rtdetr"), default="intel")
    p.add_argument("--panels", nargs="+", choices=("historical", "stress"), default=[])
    args = p.parse_args()
    os.umask(0o077)
    destination = args.out or args.root / "reports" / args.detector / "arrival"
    with threadpool_limits(limits=1):
        run(args.root, args.detector, destination, args.panels, calibrate=args.action == "fit")


if __name__ == "__main__":
    main()
