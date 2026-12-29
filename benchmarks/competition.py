"""Conditional choice with a null state and co-visible source measurements."""

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from mtmc.appearance import Probe, matrix
from mtmc.association import Estimator
from mtmc.benchmark import Trial
from mtmc.competition import METHODS, alternatives, predict, source_slots, view_groups
from mtmc.confidence import evidence
from mtmc.diffusion import Diffusion, Settings
from mtmc.evaluate import compare
from mtmc.links import Links
from mtmc.runtime import store_json
from mtmc.scene import SEVEN, Scene
from mtmc.search import detector_kind

from . import drift, policy, source_views
from .controls import graph_index
from .corpus import SPLITS
from .diffusion import folds
from .draw_features import draws
from .freeze import FROZEN, verify
from .metrics import Case, decisions, grade, summarize
from .source_draws import trials
from .study import PANELS, load_cases, summary_csv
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
    if detector == "rtdetr":
        detector = json.loads((FROZEN / "models-rt" / "fit.json").read_text())["detector"]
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


REFERENCES = ("gallery10", "listwise", "association")
SEEN = ("historical", "stress")


def session(s: str, root: Path, suffix: str, params: dict, expanded: bool) -> list[Case]:
    if not any(s in PANELS[p] for p in (*SEEN, "development")):
        raise ValueError("Unexpected recording in the competing-query study")
    if detector_kind(s, SEVEN) != params["detector"]:
        raise ValueError("Incompatible detector for competing-query study")
    folder = root / (("source-views" if expanded else "study") + suffix)
    meta, rows = load_cases(folder, s, "seven")
    expected = verify(FROZEN) if expanded else params["reference"]
    if meta["settings"] != expected:
        raise ValueError("Different parameters for the reference system")
    scene = Scene(s, SEVEN)
    if expanded:
        source_views.extend(s, suffix, root / "source-draws", rows)
        queries = list(trials(s, root / "source-draws"))
    else:
        queries = [
            Trial("draw", pid, seed, frame)
            for pid, frame, seed, _ in draws(s, vision=False)
            if seed.t < scene.T
        ]
    models = FROZEN / ("models-rt" if suffix else "models-v1")
    model, net, _ = graph_index(s, "seven", models, FROZEN / ("diff-models" + suffix))
    x = net.gallery.x
    for k in ("cam", "box", "conf", "feat", "col"):
        np.testing.assert_array_equal(getattr(x.obs, k), getattr(scene.obs, k))
    generic = Links.build(x, Estimator.load(models / "generic.npz"), None, known_distance=False)
    plain = Diffusion.build(net.gallery, generic.walk)
    for j, (q, trial) in enumerate(zip(rows, queries, strict=True)):
        probe = Probe(trial.seed, trial.frame)
        pred, diag = predict(net, model.ranker, probe, params["weights"])
        alt, diag_plain = predict(plain, model.ranker, probe, params["weights"])
        pred["competition_generic"] = alt["competition"]
        ranked = {k: x.expand(v) for k, v in pred.items()}
        measured = grade(scene, trial, ranked)
        for name in ("box", "meta", "truth", "rival_listwise"):
            np.testing.assert_array_equal(q[name], measured[name])
        np.testing.assert_array_equal(q["listwise"][[0, 2, 3]], measured["listwise"][[0, 2, 3]])
        np.testing.assert_allclose(q["listwise"][1], measured["listwise"][1], atol=1e-7)
        mask = x.obs.good.copy()
        mask[trial.seed.t] = False
        for k in METHODS:
            q[k] = measured[k]
            q["rival_" + k] = measured["rival_" + k]
            q["evidence_" + k] = evidence(ranked[k], mask)
        # These labels and convergence checks never reach the scorer.
        source = scene.who[x.obs.good][source_slots(x, probe)]
        q["peers"] = source[(source >= 0) & (source != trial.pid)]
        q["source_boxes"] = np.asarray(len(source))
        q["messages"] = np.array([[u.steps, u.residual, u.converged] for u in (diag, diag_plain)])
        if (j + 1) % 25 == 0 or j + 1 == len(rows):
            print(s, "expanded" if expanded else "original", j + 1, "of", len(rows), flush=True)
    return rows


def diagnostics(qs: list[Case], cuts: dict) -> dict:
    msg = np.stack([q["messages"] for q in qs])
    solver = {}
    for label, v in zip(("actual", "generic"), np.moveaxis(msg, 1, 0), strict=True):
        solver[label] = dict(
            converged=int(v[:, 2].sum()),
            max_steps=int(v[:, 0].max()),
            max_residual=float(v[:, 1].max()),
            median_steps=float(np.median(v[:, 0])),
        )
    sources = {}
    for label, present in (("with_other", True), ("without_other", False)):
        group = [q for q in qs if bool(len(q["peers"])) == present]
        if not group:
            continue
        outcomes = {}
        for k, cut in cuts.items():
            n = 0
            rival = 0
            special = 0
            for q in group:
                ids = q["rival_" + k]
                accepted = decisions(q, k, cut["balanced"])
                n += int((q["truth"][0] & (q[k][0] == 1)).sum())
                rival += int(((ids >= 0) & accepted).sum())
                special += int((np.isin(ids, q["peers"]) & accepted).sum())
            outcomes[k] = dict(top1=n, rival=rival, source_rival=special)
        sources[label] = dict(
            starts=len(group),
            peers=sum(len(q["peers"]) for q in group),
            boxes=sum(int(q["source_boxes"]) for q in group),
            visible=sum(int((q["truth"][0] & q["truth"][1]).sum()) for q in group),
            methods=outcomes,
        )
    return dict(sources=sources, solver=solver)


def run(root: Path, detector: str, out: Path, action: str, panels: list[str]) -> None:
    if (
        action not in ("fit", "calibrate", "report")
        or (action == "report") != bool(panels)
        or set(panels) - set(SEEN)
    ):
        raise ValueError(
            "Use 000/004 for fit, 020 for calibration and only previously seen panels for evaluation"
        )
    suffix = "-rt" if detector == "rtdetr" else ""
    frozen = verify(FROZEN)
    model = root / ("competition" + suffix)
    fitted = model / "odds.json"
    calibration = model / "decision.json"
    if action == "fit":
        weights = train(detector)
        store_json(fitted, weights)
        print("Fitted competing sources", weights["fit"], flush=True)
        return
    main = json.loads((FROZEN / ("policies" + suffix) / "seven.json").read_text())
    params = json.loads(fitted.read_text())
    params.update(frozen=frozen["sha256"], reference=main["settings"])
    if params["training"] != list(SPLITS["fit"]):
        raise ValueError("Incompatible training sessions")
    if action == "report":
        meta = json.loads(calibration.read_text())
        if meta["ranking"] != params:
            raise ValueError("Calibration belongs to another fit")
        decision = meta["decision"]
    for panel in panels or ["development"]:
        for expanded in (False, True) if panels else (False,):
            rows = []
            for s in PANELS[panel]:
                rows.extend(session(s, root, suffix, params, expanded))
            if action == "calibrate":
                decision = policy.fit(rows, METHODS, {})
                store_json(calibration, dict(ranking=params, decision=decision))
            else:
                policy.apply(rows, METHODS, decision["confidence"])
            policy.apply(rows, REFERENCES, main["confidence"])
            cuts = {k: main["cutoffs"][k] for k in REFERENCES} | decision["cutoffs"]
            methods = summarize(rows, cuts)
            for k in (*REFERENCES[1:], *METHODS):
                methods[k]["confidence"] = policy.audit(rows, k)
            report = dict(
                methods=methods,
                diagnostics=diagnostics(rows, cuts),
                longest_rival={k: drift.spanned(rows, cuts, k, True) for k in cuts},
                comparisons={
                    k + "_minus_" + ref: compare(rows, ref, k)
                    for k, ref in (
                        ("competition", "independent"),
                        ("competition", "listwise"),
                        ("competition", "competition_generic"),
                        ("listwise_competition", "listwise"),
                    )
                },
            )
            if action == "calibrate":
                report["parameters"] = dict(ranking=params, decision=decision)
            label = "competition_views" if expanded else "competition"
            file = out / label / (panel + "_seven")
            store_json(file.with_suffix(".json"), report)
            summary_csv(file.with_suffix(".csv"), report)
            print(panel, label, {k: v["all"]["top1_pct"] for k, v in methods.items()}, flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("fit", "calibrate", "report"))
    p.add_argument("--root", type=Path, default=Path(".local"))
    p.add_argument("--detector", choices=("intel", "rtdetr"), default="intel")
    p.add_argument("--panels", nargs="+", choices=SEEN, default=[])
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    os.umask(0o077)
    with threadpool_limits(limits=1):
        run(a.root, a.detector, a.out or a.root / "reports" / a.detector, a.action, a.panels)


if __name__ == "__main__":
    main()
