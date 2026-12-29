"""Can the initial rectangle recover a simultaneous reference without using its label?"""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from mtmc.ann import annotations
from mtmc.appearance import Probe, matrix
from mtmc.association import Estimator
from mtmc.benchmark import Trial
from mtmc.confidence import evidence
from mtmc.diffusion import Ranker, Settings
from mtmc.evaluate import compare
from mtmc.projection import METHODS, Projection, cues, geometry, project
from mtmc.runtime import LAYOUT, WORK, store_json
from mtmc.scene import SEVEN, Scene
from mtmc.search import detector_kind

from . import policy
from .controls import graph_index
from .corpus import SPLITS
from .diffusion import fit, folds
from .draw_features import draws
from .drift import report as drift
from .metrics import summarize
from .study import PANELS, bundle_digest, load_cases, score_case, summary_csv
from .train import Dataset, Rows

REFERENCES = ("gallery10", "listwise", "diffusion")


def examples(d: Dataset) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Supervise measured matches from actual label boxes at and around report times."""
    if d.layout != "seven" or d.recording not in SPLITS["fit"]:
        raise ValueError("Project using a complete training video")
    x = d.x
    source = []
    for c in SEVEN:
        for f, boxes in annotations(d.recording, c).items():
            t = (f - 1 + 15) // 30
            delta = f - 1 - t * 30
            if delta not in (-12, 0, 12) or t >= x.obs.shape[0]:
                continue
            for pid, *bb in boxes:
                source.append((t, delta, c, pid, *bb))
    data = np.asarray(source)
    boxes = data[:, 4:].clip(0, [1080, 720, 1080, 720])
    valid = (boxes[:, 2:] > boxes[:, :2]).all(1)
    times, deltas, cams, ids = data[valid, :4].T.astype(int)
    size = np.bincount(x.time, minlength=x.obs.shape[0])[times]
    start = np.asarray(np.searchsorted(x.time, times))
    i = np.repeat(np.arange(len(times)), size)
    j = start[i] + np.arange(len(i)) - np.repeat(size.cumsum() - size, size)
    np.testing.assert_array_equal(times[i], x.time[j])
    fields = geometry(
        cams[i],
        x.cam[j],
        boxes[valid][i],
        x.box[j],
        deltas[i] / 30,
        x.conf[j],
        x.static["overlap"][j],
    )
    return fields, ids[i] == d.ids[j]


def train(out: Path) -> None:
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    parts = SPLITS["fit"]
    recordings = {detector_kind(s, SEVEN) for s in parts}
    if len(recordings) != 1:
        raise ValueError("Inconsistent training inputs")
    data = [Dataset.read(s, layout, vision=False) for s in parts for layout in LAYOUT]
    labelled = {d.recording: examples(d) for d in data if d.layout == "seven"}
    sizes = {s: {"comparisons": len(y), "matched": int(y.sum())} for s, (_, y) in labelled.items()}

    def predictor(held: str | None) -> Estimator:
        task = Rows()
        for s, (fields, y) in labelled.items():
            if s != held:
                task.add(fields, y)
        return task.fit("geometry", out if held is None else None)

    learned = {s: predictor(s) for s in parts}
    schema: tuple[str, ...] = ()
    samples, labels, indices = [], [], []
    offset = 0
    for d, net in folds(data, Settings()):
        x = d.x
        for pid, probe in d.probes():
            i, w = project(net, probe, learned[d.recording])
            fields = net.fields(probe) | cues(net, probe, i, w)
            if schema and tuple(fields) != schema:
                raise ValueError("Inconsistent columns")
            schema = tuple(fields)
            use = x.time != probe.seed.t
            samples.append(matrix(fields)[use])
            labels.append(d.ids[use] == pid)
            indices.append(offset + x.time[use])
            offset += x.obs.shape[0]
    ranker, info = fit(
        schema, np.concatenate(samples), np.concatenate(labels), np.concatenate(indices)
    )
    predictor(None)
    store_json(
        out / "ranker.json",
        dict(
            training=list(parts),
            detector=recordings.pop(),
            counts=sizes,
            fit=info,
            settings=asdict(Settings()),
            ranker=asdict(ranker),
        ),
    )
    print("Complete", sizes, flush=True)


def evaluate(root: Path, suffix: str, layout: str, panel: str, *, calibrate: bool) -> dict:
    if calibrate and panel != "development":
        raise ValueError("Calibration is confined to 020")
    models = root / ("models" + (suffix or "-v1"))
    diffusion = root / ("diff-models" + suffix)
    folder = root / ("projection" + suffix)
    setup = json.loads((folder / "ranker.json").read_text())
    baseline = json.loads((root / ("policies" + suffix) / f"{layout}.json").read_text())
    if setup["training"] != list(SPLITS["fit"]) or setup["settings"] != asdict(Settings()):
        raise ValueError("Unexpected geometry fit")
    settings = dict(models=bundle_digest(models), diffusion=bundle_digest(diffusion))
    if any(baseline["settings"][k] != v for k, v in settings.items()):
        raise ValueError("Mismatched graph and policy")
    settings["projection"] = bundle_digest(folder)
    estimator = Projection(Estimator.load(folder / "geometry.npz"), Ranker(**setup["ranker"]))
    rows = []
    counts: Counter = Counter()
    for s in PANELS[panel]:
        cams = LAYOUT[layout]
        if detector_kind(s, cams) != setup["detector"]:
            raise ValueError("Projection input mismatch")
        meta, reference = load_cases(root / ("study" + suffix), s, layout)
        if meta["settings"] != baseline["settings"]:
            raise ValueError("Mismatched reference")
        model, net, _ = graph_index(s, layout, models, diffusion)
        sc = Scene(s, cams)
        x = net.gallery.x
        np.testing.assert_array_equal(sc.obs.box, x.obs.box)
        ys = sc.who[sc.obs.good]
        starts = [
            (p, f, a) for p, f, a, _ in draws(s, vision=False) if a.t < meta["common_seconds"]
        ]
        for (pid, frame, seed), q in zip(starts, reference, strict=True):
            probe = Probe(seed, frame)
            values, (indices, weights) = estimator.scores(net, probe)
            values["listwise"] = x.expand(model.ranker.score(net.fields(probe)))
            new = score_case(sc, Trial("draw", pid, seed, frame), values)
            for k in ("meta", "box", "truth"):
                np.testing.assert_array_equal(q[k], new[k])
            np.testing.assert_array_equal(q["listwise"][[0, 2, 3]], new["listwise"][[0, 2, 3]])
            np.testing.assert_allclose(q["listwise"][1], new["listwise"][1], atol=1e-7)
            active = sc.obs.good.copy()
            active[seed.t] = False
            for name in METHODS:
                new["evidence_" + name] = evidence(values[name], active)
                for key in (name, "evidence_" + name, "rival_" + name):
                    q[key] = new[key]
            rows.append(q)
            counts["starts"] += 1
            other = x.cam[indices] != seed.c
            correct = ys[indices] == pid
            counts["other_matching_camera"] += int(np.any(correct & other))
            counts["same_matching_camera"] += int(np.any(correct & ~other))
            if other.any():
                counts["other_proposal"] += 1
                best = np.where(other, weights, -1).argmax()
                counts["other_top1"] += int(correct[best])
        print("Scored", s, layout, len(reference), flush=True)
    policy_path = root / ("projection-policy" + suffix) / f"{layout}.json"
    if calibrate:
        cfg = policy.fit(rows, METHODS, {})
        store_json(policy_path, dict(**cfg, settings=settings, layout=layout))
    cfg = json.loads(policy_path.read_text())
    if cfg["settings"] != settings or cfg["layout"] != layout or cfg["calibration"] != "020":
        raise ValueError("Incorrect calibration")
    policy.apply(rows, METHODS, cfg["confidence"])
    policy.apply(rows, REFERENCES, baseline["confidence"])
    cuts = {k: baseline["cutoffs"][k] for k in REFERENCES} | cfg["cutoffs"]
    methods = summarize(rows, cuts)
    return dict(
        seed=counts,
        methods=methods,
        drift=drift(rows, cuts),
        comparisons={
            f"projection_minus_{k}": compare(rows, k, "projection")
            for k in ("listwise", "projection_same", "projection_permuted")
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "calibrate", "report"))
    parser.add_argument("--root", type=Path, default=Path(".local"))
    parser.add_argument("--detector", choices=("intel", "rtdetr"), default="intel")
    parser.add_argument("--out", type=Path, default=WORK / "projection")
    parser.add_argument("--layouts", nargs="+", choices=tuple(LAYOUT), default=["seven", "four"])
    parser.add_argument("--panels", nargs="+", choices=tuple(PANELS))
    args = parser.parse_args()
    suffix = "-rt" if args.detector == "rtdetr" else ""
    if args.action != "report" and args.panels:
        parser.error("Only report takes evaluation panels")
    with threadpool_limits(limits=1):
        if args.action == "fit":
            train(args.root / ("projection" + suffix))
            return
        if args.action == "report" and not args.panels:
            parser.error("Specify panels")
        for label in args.panels or ["development"]:
            for layout in args.layouts:
                stats = evaluate(
                    args.root, suffix, layout, label, calibrate=args.action == "calibrate"
                )
                stem = args.out / f"{label}_{layout}"
                store_json(stem.with_suffix(".json"), stats)
                summary_csv(stem.with_suffix(".csv"), stats)
                print(
                    label,
                    layout,
                    stats["seed"],
                    {k: v["all"]["top1_pct"] for k, v in stats["methods"].items()},
                    flush=True,
                )


if __name__ == "__main__":
    main()
