"""Test seven-camera searches started in every eligible source view on the same recordings."""

import argparse
import json
import os
from collections import defaultdict
from copy import copy
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from mtmc.ann import annotations
from mtmc.appearance import Probe
from mtmc.association import Estimator
from mtmc.benchmark import Trial
from mtmc.confidence import evidence
from mtmc.continuity import Continuation, LocalGallery
from mtmc.diffusion import Diffusion
from mtmc.evaluate import compare, stats
from mtmc.links import Links
from mtmc.manual import attach
from mtmc.runtime import store_json
from mtmc.scene import SEVEN, Scene, iou
from mtmc.search import detector_kind, frozen_index

from . import drift, policy
from .controls import graph_index
from .draw_features import draws as original_draws
from .freeze import FROZEN, verify
from .metrics import Case, Cutoffs, grade, summarize
from .source_draws import trials
from .study import PANELS, Index, exposed, load_cases, score_case, store_private, summary_csv

METHODS = ("gallery10", "listwise", "listwise_generic", "listwise_permuted", "survival")
GROUPS = ("primary", "same_day", "historical", "stress")
FOLLOWUP = ("direct", "association", "association_generic", "permuted")


class ViewIndex:
    """Use the frozen models with only observations and an off-grid probe."""

    def __init__(self, recording: str, suffix: str):
        self.recording = recording
        models = FROZEN / ("models-rt" if suffix else "models-v1")
        diffusion = FROZEN / ("diff-models" + suffix)
        weights = json.loads((FROZEN / ("continuity" + suffix) / "continuation.json").read_text())
        if weights["detector"] != detector_kind(recording, SEVEN):
            raise ValueError("Mismatched detector")
        model, net, topology = graph_index(recording, "seven", models, diffusion)
        self.ranker = model.ranker
        x = net.gallery.x
        self.obs = x.obs
        self.control, _, _ = frozen_index(recording, "seven", rate=10)
        for k in ("cam", "box", "conf", "feat", "col"):
            np.testing.assert_array_equal(getattr(self.obs, k), getattr(self.control.o, k))
        self.graphs = {"listwise": net}
        edge = Estimator.load(models / "generic.npz")
        generic = Links.build(x, edge, None, known_distance=False)
        self.graphs["listwise_generic"] = Diffusion.build(net.gallery, generic.walk)
        keys = np.r_[0, np.random.default_rng(77).permutation(np.arange(1, 8))]
        changed = copy(x)
        changed.cam = keys[x.cam]
        permuted = Links.build(changed, Estimator.load(models / "edge.npz"), topology)
        self.graphs["listwise_permuted"] = Diffusion.build(net.gallery, permuted.walk)
        continuation = Continuation(**weights["model"])
        soft = LocalGallery.pool(net.gallery, continuation.predict(x))
        self.graphs["survival"] = Diffusion.build(soft, net.temporal)

    def scores(self, probe: Probe) -> dict[str, np.ndarray]:
        old = self.control
        timed = attach(probe.seed, probe.frame, self.recording, old.motion)
        first = old.motion.run(old.graph, old.appearance, timed, "multi")[1]
        return {
            "gallery10": first,
            **{
                key: net.gallery.x.expand(self.ranker.score(net.fields(probe)))
                for key, net in self.graphs.items()
            },
        }


def check_reference(s: str, root: Path, suffix: str) -> None:
    """Replay a historical start through the reduced model set before varying seeds."""
    scene = Scene(s, SEVEN)
    index = ViewIndex(s, suffix)
    pid, frame, seed, _ = next(a for a in original_draws(s, vision=False) if a[2].t < scene.T)
    actual = grade(scene, Trial("draw", pid, seed, frame), index.scores(Probe(seed, frame)))
    for family in ("study", "continuity"):
        with np.load(
            root / (family + suffix) / f"{s}_seven" / "0000.npz", allow_pickle=False
        ) as expected:
            for k in ("truth", "meta", "box"):
                np.testing.assert_array_equal(actual[k], expected[k])
            for k in ("survival",) if family == "continuity" else METHODS[:-1]:
                np.testing.assert_array_equal(actual[k][[0, 2, 3]], expected[k][[0, 2, 3]])
                np.testing.assert_allclose(actual[k][1], expected[k][1], atol=1e-7, rtol=1e-6)
    print("Checked all five source-view rankings", s, flush=True)


def score(s: str, run: Path, draws: Path, suffix: str, manifest: dict) -> None:
    index = ViewIndex(s, suffix)
    scene = Scene(s, SEVEN)
    for k in ("cam", "box", "conf", "feat", "col"):
        np.testing.assert_array_equal(getattr(index.obs, k), getattr(scene.obs, k))
    seen = exposed()
    folder = run / f"{s}_seven"
    data = list(trials(s, draws))
    for number, trial in enumerate(data):
        scores = index.scores(Probe(trial.seed, trial.frame))
        q = grade(scene, trial, scores, exposed=seen)
        valid = index.obs.good.copy()
        valid[trial.seed.t] = False
        for name in METHODS[1:]:
            q["evidence_" + name] = evidence(scores[name], valid)
        store_private(folder / f"{number:04d}.npz", q)
    store_json(
        folder / "index.json",
        dict(
            recording=s,
            layout="seven",
            queries=len(data),
            settings=manifest,
            detector=detector_kind(s, SEVEN),
        ),
    )
    print("Scored source views", s, len(data), flush=True)


def camera_balanced(qs: list[Case], name: str) -> dict:
    """Pool within a person and source camera. Average cameras then people."""
    by_view: dict[tuple[int, int], np.ndarray] = defaultdict(lambda: np.zeros(2, dtype=int))
    for q in qs:
        active, visible = q["truth"][:2]
        use = active & visible
        by_view[(int(q["meta"][0]), int(q["meta"][3]))] += [
            np.sum((q[name][0] == 1) & use),
            np.sum(use),
        ]
    by_key: dict[int, list[float]] = defaultdict(list)
    for (key, _), (a, b) in by_view.items():
        if b:
            by_key[key].append(a / b)
    return dict(
        keys=len(by_key),
        key_views=len(by_view),
        eligible_key_views=sum(map(len, by_key.values())),
        top1_pct=round(100 * float(np.mean([np.mean(v) for v in by_key.values()])), 3)
        if by_key
        else None,
    )


def breakdown(qs: list[Case], cuts: Cutoffs) -> dict:
    return dict(
        starts=len(qs),
        keys=len({int(q["meta"][0]) for q in qs}),
        methods={k: stats(qs, k, cut) for k, cut in cuts.items()},
        paired=compare(qs, "gallery10", "listwise"),
    )


def longest_rival(qs: list[Case], cuts: Cutoffs, name: str) -> dict | None:
    """Post-hoc calibration and seed overlap on the worst observed rival interval."""
    result = drift.spanned(qs, cuts, name, True)
    found = drift.worst(qs, name, cuts[name]["balanced"], True)
    if result is None or found is None:
        return None
    q, span = found
    p, f, _, c = q["meta"][:4]
    other = int(q["rival_" + name][span][0])
    boxes = annotations(str(q["recording"]), int(c))[int(f)]
    overlap = {k: float(iou(q["box"][None], np.asarray([box]))[0, 0]) for k, *box in boxes}
    result["selection"] = dict(
        camera=int(c),
        target_iou=overlap[p],
        rival_iou=overlap.get(other),
        other_iou=max((v for k, v in overlap.items() if k != p), default=None),
    )
    # Gallery scores are uncalibrated. Use the actual cutoffs for this interval.
    score = q[name][1, span]
    result["decision_score"] = dict(
        min=float(score.min()),
        median=float(np.median(score)),
        max=float(score.max()),
        is_forecast=("post_" + name in q),
        strict_claims=int((score >= cuts[name]["strict"]).sum()),
    )
    return result


def append_followup(original: Case, extra: Case) -> None:
    """Add only the four frozen association scores to the existing request in memory."""
    for key in ("recording", "meta", "box", "truth", "views", "unseen", "omitted"):
        np.testing.assert_array_equal(original[key], extra[key])
    for name in FOLLOWUP:
        for prefix in ("", "rival_", "evidence_"):
            original[prefix + name] = extra[prefix + name]


def extend(s: str, suffix: str, draws: Path, qs: list[Case]) -> None:
    """Post hoc check of frozen methods. No changes to primary scores or private source draws."""
    scene = Scene(s, SEVEN)
    models = FROZEN / ("models-rt" if suffix else "models-v1")
    index = Index(s, "seven", models).main
    index.graphs = {name: index.graphs[name] for name in FOLLOWUP[1:]}
    for k in ("cam", "box", "conf", "feat", "col"):
        np.testing.assert_array_equal(getattr(index.features.obs, k), getattr(scene.obs, k))
    seen = exposed()
    for q, trial in zip(qs, trials(s, draws), strict=True):
        scores = index.score(Probe(trial.seed, trial.frame), controls=True)
        subset = {name: scores[name] for name in FOLLOWUP}
        append_followup(q, score_case(scene, trial, subset, exposed_ids=seen))
    print("Matched existing starts", s, len(qs), flush=True)


def report(
    panel: str, run: Path, suffix: str, manifest: dict, out: Path, *, followup: bool = False
) -> None:
    main = json.loads((FROZEN / ("policies" + suffix) / "seven.json").read_text())
    extra = json.loads((FROZEN / ("continuity" + suffix) / "seven.json").read_text())
    names = ("gallery10", "listwise", *FOLLOWUP) if followup else METHODS
    cuts = {k: (extra if k == "survival" else main)["cutoffs"][k] for k in names}
    rows = []
    sessions = {}
    for s in PANELS[panel]:
        meta, qs = load_cases(run, s, "seven")
        if meta["settings"] != manifest or (meta["detector"] != "intel") != bool(suffix):
            raise ValueError("Different detector or frozen parameters")
        if followup:
            extend(s, suffix, run.parent / "source-draws", qs)
        else:
            policy.apply(qs, ["survival"], extra["confidence"])
        policy.apply(qs, [k for k in names if k != "survival"], main["confidence"])
        sessions[s] = breakdown(qs, cuts)
        rows.extend(qs)
    cameras = {}
    for c in SEVEN:
        group = [q for q in rows if q["meta"][3] == c]
        if group:
            cameras[c] = breakdown(group, cuts)
    methods = summarize(rows, cuts)
    for name in names[1:]:
        methods[name]["confidence"] = policy.audit(rows, name)
    subject = "association" if followup else "listwise"
    comparisons = ("association_generic", "permuted") if followup else METHODS[2:4]
    result = dict(
        methods=methods,
        longest_rival={
            k: longest_rival(rows, cuts, k)
            for k in ("gallery10", "listwise", "association" if followup else "survival")
        },
        by_recording=sessions,
        by_camera=cameras,
        balanced={k: camera_balanced(rows, k) for k in names},
        topology={k: compare(rows, k, subject) for k in comparisons},
    )
    if followup:
        result["post_hoc"] = compare(rows, "listwise", subject)
    store_json(out / f"{panel}_seven.json", result)
    summary_csv(out / f"{panel}_seven.csv", result)
    print("Source views", panel, {k: v["all"]["top1_pct"] for k, v in methods.items()}, flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("score", "report", "verify", "extend"))
    p.add_argument("--root", type=Path, default=Path(".local"))
    p.add_argument("--panels", choices=GROUPS, nargs="+", required=True)
    p.add_argument("--detector", choices=("intel", "rtdetr"), default="intel")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    os.umask(0o077)
    suffix = "-rt" if args.detector == "rtdetr" else ""
    run = args.root / ("source-views" + suffix)
    followup = args.action == "extend"
    directory = "source_robustness" if followup else "source_views"
    out = args.out or args.root / "reports" / args.detector / directory
    manifest = verify(FROZEN)
    with threadpool_limits(limits=1):
        for panel in args.panels:
            if args.action == "verify":
                for s in PANELS[panel]:
                    check_reference(s, args.root, suffix)
            elif args.action == "score":
                for s in PANELS[panel]:
                    score(s, run, args.root / "source-draws", suffix, manifest)
            else:
                report(panel, run, suffix, manifest, out, followup=followup)


if __name__ == "__main__":
    main()
