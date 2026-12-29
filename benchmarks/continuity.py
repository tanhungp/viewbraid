"""Fit within-track continuation and isolate its effect on the frozen seven-view ranker."""

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from mtmc.appearance import Probe
from mtmc.benchmark import Trial
from mtmc.confidence import evidence
from mtmc.continuity import Continuation, LocalGallery, adjacent, covariates
from mtmc.diffusion import Diffusion
from mtmc.evaluate import compare
from mtmc.runtime import store_json
from mtmc.scene import SEVEN, Scene
from mtmc.search import detector_kind

from . import drift, policy
from .controls import graph_index
from .corpus import SPLITS
from .draw_features import draws
from .metrics import Case, grade, summarize
from .study import PANELS, bundle_digest, digest, load_cases, store_private, summary_csv
from .train import Dataset

REFERENCES = ("gallery10", "diffusion", "listwise")
METHODS = ("survival", "constant_survival", "observation_only")
GRID = (0.01, 0.1, 1.0, 10.0)


def purity(ids: np.ndarray, group: np.ndarray) -> dict:
    """Measure ambiguity without treating unassigned proposals as a common person."""
    i, j = adjacent(group)
    known = (ids[i] >= 0) & (ids[j] >= 0)
    mixed, minority, switches = 0, 0, 0
    for g in np.unique(group):
        seq = ids[(group == g) & (ids >= 0)]
        if len(seq):
            minority += len(seq) - int(np.bincount(seq).max())
            switches += int((seq[1:] != seq[:-1]).sum())
            if np.unique(seq).size > 1:
                mixed += len(seq)
    return dict(
        tracks=len(np.unique(group)),
        assigned=int((ids >= 0).sum()),
        mixed=mixed,
        minority=minority,
        changes_across_assigned=switches,
        adjacent=int(known.sum()),
        changes_adjacent=int((known & (ids[i] != ids[j])).sum()),
    )


def logistic(x: np.ndarray, y: np.ndarray, c: float) -> tuple[np.ndarray, float]:
    scaler = StandardScaler()
    features = scaler.fit_transform(x)
    model = LogisticRegression(C=c, max_iter=1000, random_state=1721).fit(features, y)
    weights = model.coef_[0] / scaler.scale_
    intercept = float(model.intercept_[0] - scaler.mean_ @ weights)
    np.testing.assert_allclose(
        x @ weights + intercept, model.decision_function(features), atol=1e-10
    )
    return weights, intercept


def fit(out: Path) -> None:
    train = SPLITS["fit"]
    kinds = {detector_kind(s, SEVEN) for s in train}
    if len(kinds) != 1:
        raise ValueError("Different detectors during fitting")
    counts = {}
    pairs = {}
    columns: tuple[str, ...] = ()
    for s in train:
        data = Dataset.read(s, "seven", vision=False)
        x, ids = data.x, data.ids
        counts[s] = purity(ids, x.group)
        i, j = adjacent(x.group)
        good = (ids[i] >= 0) & (ids[j] >= 0)
        names, values = covariates(x)
        if columns and columns != names:
            raise ValueError("Changed predictor fields")
        columns = names
        pairs[s] = values[good], (ids[i] == ids[j])[good]
    scores: list[dict] = []
    for c in GRID:
        errors = []
        for held in train:
            xt, yt = pairs[held]
            x, y = (
                np.concatenate(part)
                for part in zip(*(pairs[s] for s in train if s != held), strict=True)
            )
            w, b = logistic(x, y, c)
            v = xt @ w + b
            errors.append(float(np.mean(np.logaddexp(0, np.where(yt, -v, v)))))
        scores.append(dict(inverse_penalty=c, losses=errors, mean=float(np.mean(errors))))
    selected = min(scores, key=lambda s: s["mean"])["inverse_penalty"]
    x, y = (np.concatenate(part) for part in zip(*pairs.values(), strict=True))
    w, b = logistic(x, y, selected)
    fitted = Continuation(list(columns), w.tolist(), b, float(y.mean()))
    store_json(
        out,
        dict(
            training=train,
            detector=kinds.pop(),
            counts=counts,
            scores=scores,
            inverse_penalty=selected,
            model=asdict(fitted),
        ),
    )
    print("Fitted", out, "inverse penalty", selected, "adjacent pairs", len(y), flush=True)


def score(s: str, root: Path, suffix: str, run: Path) -> None:
    source = run / "continuation.json"
    spec = json.loads(source.read_text())
    if spec["detector"] != detector_kind(s, SEVEN) or tuple(spec["training"]) != SPLITS["fit"]:
        raise ValueError("Different detector or fit split")
    fit = Continuation(**spec["model"])
    meta, rows = load_cases(root / ("study" + suffix), s, "seven")
    models = root / ("models-rt" if suffix else "models-v1")
    diffusion = root / ("diff-models" + suffix)
    settings = dict(models=bundle_digest(models), diffusion=bundle_digest(diffusion))
    if any(meta["settings"][k] != v for k, v in settings.items()):
        raise ValueError("Changed baseline")
    model, net, _ = graph_index(s, "seven", models, diffusion)
    x = net.gallery.x
    prob = fit.predict(x)
    sc = Scene(s, SEVEN)
    np.testing.assert_array_equal(sc.obs.box, x.obs.box)
    np.testing.assert_array_equal(sc.obs.cam, x.obs.cam)
    ids = sc.who[x.obs.good]
    diag = purity(ids, x.group)
    i, j = adjacent(x.group)
    use = (ids[i] >= 0) & (ids[j] >= 0)
    truth = (ids[i] == ids[j])[use]
    null = np.full_like(prob, fit.constant)
    if use.any():
        diag["log_loss"] = float(log_loss(truth, prob[use], labels=[0, 1]))
        diag["null_loss"] = float(log_loss(truth, null[use], labels=[0, 1]))
    folder = run / f"{s}_seven"
    starts = [item for item in draws(s, vision=False) if item[2].t < meta["common_seconds"]]
    scores: list[dict] = [{} for _ in starts]
    for name, weight in zip(METHODS, (prob, null, np.zeros_like(prob)), strict=True):
        gallery = LocalGallery.pool(net.gallery, weight)
        graph = Diffusion.build(gallery, net.temporal)
        for group, (_, frame, seed, _) in zip(scores, starts, strict=True):
            fields = graph.fields(Probe(seed, frame))
            group[name] = x.expand(model.ranker.score(fields))
        del gallery, graph
    for k, (q, (pid, frame, seed, _), ranking) in enumerate(zip(rows, starts, scores, strict=True)):
        extra = grade(sc, Trial("draw", pid, seed, frame), ranking)
        for field in ("truth", "box", "meta"):
            np.testing.assert_array_equal(q[field], extra[field])
        active = x.obs.good.copy()
        active[seed.t] = False
        for name, value in ranking.items():
            extra["evidence_" + name] = evidence(value, active)
        store_private(folder / f"{k:04d}.npz", extra)
    store_json(
        folder / "index.json",
        dict(
            recording=s,
            layout="seven",
            queries=len(rows),
            settings=dict(**settings, continuation=digest(source)),
            diagnostics=diag,
        ),
    )
    print("Scored", s, len(starts), flush=True)


def report(panel: str, root: Path, suffix: str, run: Path, out: Path) -> None:
    ref = json.loads((root / ("policies" + suffix) / "seven.json").read_text())
    cfg = json.loads((run / "seven.json").read_text())
    examples: list[Case] = []
    counts = {}
    for s in PANELS[panel]:
        meta, extra = load_cases(run, s, "seven")
        old, source = load_cases(root / ("study" + suffix), s, "seven")
        if meta["settings"] != cfg["settings"] or old["settings"] != ref["settings"]:
            raise ValueError("Mismatched calibration")
        counts[s] = meta["diagnostics"]
        policy.apply(source, REFERENCES, ref["confidence"])
        policy.apply(extra, METHODS, cfg["confidence"])
        for q, item in zip(source, extra, strict=True):
            for k in ("truth", "box", "meta"):
                np.testing.assert_array_equal(q[k], item[k])
            for name in METHODS:
                for prefix in ("", "rival_", "post_", "evidence_"):
                    q[prefix + name] = item[prefix + name]
            examples.append(q)
    cuts = {k: ref["cutoffs"][k] for k in REFERENCES} | cfg["cutoffs"]
    methods = summarize(examples, cuts)
    for name in methods:
        methods[name]["confidence"] = policy.audit(examples, name)
    result = dict(
        tracks=counts,
        methods=methods,
        listwise_comparison={k: compare(examples, "listwise", k) for k in METHODS},
        failures=drift.report(examples, cuts),
    )
    store_json(out / f"{panel}_seven.json", result)
    summary_csv(out / f"{panel}_seven.csv", result)
    print(panel, {k: v["all"]["top1_pct"] for k, v in methods.items()}, flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fit", "score", "report"))
    p.add_argument("--root", type=Path, default=Path(".local"))
    p.add_argument("--panels", choices=tuple(PANELS), nargs="+")
    p.add_argument("--detector", choices=("intel", "rtdetr"), default="intel")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    os.umask(0o077)
    rt = args.detector == "rtdetr"
    suffix = "-rt" if rt else ""
    run = args.root / ("continuity" + suffix)
    out = args.out or args.root / "reports" / args.detector / "continuity"
    # Respect MTMC_CACHE in subprocesses. Check the detector separately from the split.
    if (detector_kind("000", SEVEN) != "intel") != rt:
        p.error("Set MTMC_CACHE to the corresponding detector cache")
    with threadpool_limits(limits=1):
        if args.stage == "fit":
            if args.panels:
                p.error("Fitting uses only the registered training and calibration data")
            fit(run / "continuation.json")
            score("020", args.root, suffix, run)
            meta, rows = load_cases(run, "020", "seven")
            cfg = policy.fit(rows, METHODS, {})
            store_json(run / "seven.json", dict(**cfg, settings=meta["settings"]))
            return
        if not args.panels:
            p.error("Specify one or more panels")
        for panel in args.panels:
            if args.stage == "score":
                for s in PANELS[panel]:
                    score(s, args.root, suffix, run)
            else:
                report(panel, args.root, suffix, run, out)


if __name__ == "__main__":
    main()
