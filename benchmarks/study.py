"""Score paired rough-box searches and report recording-level transfer."""

import argparse
import csv
import hashlib
import json
import os
from copy import copy
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

from mtmc.ann import annotations
from mtmc.appearance import Attachment, Features, Probe
from mtmc.association import Association, Estimator
from mtmc.benchmark import Trial
from mtmc.confidence import evidence
from mtmc.diffusion import Diffusion, Gallery
from mtmc.dino import aligned
from mtmc.evaluate import compare
from mtmc.links import Links
from mtmc.model_io import MODELS
from mtmc.runtime import LAYOUT, WORK, store_json
from mtmc.scene import SEVEN, Scene
from mtmc.search import detector_kind
from mtmc.sequence import Parameters
from mtmc.topology import Topology
from mtmc.trajectory import METHODS as DIFFUSION_METHODS
from mtmc.trajectory import Models

from . import forward, policy
from .controls import Controls, VisualControls
from .corpus import RECORDINGS, SPLITS
from .draw_features import draws
from .metrics import Case, grade, overlaps, summarize

TEST = SPLITS["primary"] + SPLITS["same_day"]
PANELS = {
    "development": ("020",),
    "historical": ("025", "026"),
    "stress": ("024",),
    "same_day": SPLITS["same_day"],
    "primary": SPLITS["primary"],
}
type ArrayMap = dict[str, np.ndarray]


@lru_cache(maxsize=1)
def exposed() -> set[int]:
    """Exposure uses every source annotation, independently of query eligibility."""
    return {
        p
        for s in SPLITS["fit"] + SPLITS["calibrate"]
        for c in SEVEN
        for rows in annotations(s, c).values()
        for p, *_ in rows
    }


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def bundle_digest(models: Path) -> dict[str, str]:
    return {p.name: digest(p) for p in sorted(models.iterdir()) if p.suffix in (".json", ".npz")}


class Index:
    """No target label or ID crosses the inference boundary."""

    def __init__(
        self,
        s: str,
        layout: str,
        models: Path,
        *,
        vision: Path | None = None,
        sequence: Path | None = None,
        diffusion: Path | None = None,
        ablations: bool = True,
        full_baseline: bool = False,
    ):
        self.ablations = ablations
        self.reference = Controls(s, layout, complete=full_baseline)
        self.obs = self.reference.obs
        cameras = LAYOUT[layout]
        motion = self.reference.motion
        attachment = Attachment.read(s, cameras)
        x = Features(self.obs, motion, attachment)
        fit_config = json.loads((models / "fit.json").read_text())
        if fit_config.get("detector", "intel") != detector_kind(s, cameras):
            raise ValueError("Training and evaluation detectors differ")
        if fit_config["vision"]:
            raise ValueError("The default branch must be trained on the original observation set")
        self.main = Association.read(x, models, ablations=ablations)
        if ablations:
            # A single predeclared derangement, affecting lookup keys only.
            changed = copy(x)
            labels = np.r_[0, np.random.default_rng(77).permutation(np.arange(1, 8))]
            changed.cam = labels[x.cam]
            self.main.graphs["permuted"] = Links.build(
                changed, Estimator.load(models / "edge.npz"), Topology.load(models / "topology.npz")
            )
        self.sequences: dict[str, tuple[Parameters, np.ndarray]] = {}
        if sequence is not None:
            for name, folder in (("sequence", "camera"), ("single", "single")):
                root = sequence / folder
                payload = json.loads((root / "sequence.json").read_text())
                if payload["detector"] != detector_kind(s, cameras):
                    raise ValueError("Sequence model detector mismatch")
                if not payload["fit"]["converged"]:
                    raise ValueError("Conditional sequence fit did not converge")
                parameters = Parameters(**payload["parameters"])
                if parameters.memory != (name == "sequence"):
                    raise ValueError("Unexpected hidden state configuration")
                topo = Topology.load(root / "topology.npz")
                variants = (
                    ["real", "generic", "permuted"] if ablations and parameters.memory else ["real"]
                )
                for variant in variants:
                    key = name if variant == "real" else f"{name}_{variant}"
                    self.sequences[key] = parameters, parameters.moves(x, topo, variant)
        self.diffusion: Models | None = None
        self.networks: dict[str, tuple[Diffusion, np.ndarray]] = {}
        if diffusion is not None:
            model = Models.read(diffusion, detector_kind(s, cameras))
            self.diffusion = model
            gallery = Gallery.build(x, model.settings)
            topology = Topology.load(models / "topology.npz")
            changes = {"": "association"}
            if ablations:
                changes.update(
                    _generic="association_generic", _permuted="permuted", _no_remote="association"
                )
            for suffix, graph in changes.items():
                variant = suffix[1:] if suffix in ("_generic", "_permuted") else "real"
                branch = (
                    gallery
                    if suffix != "_no_remote"
                    else replace(gallery, remote=csr_matrix(gallery.remote.shape, dtype="f"))
                )
                net = Diffusion.build(branch, self.main.graphs[graph].walk)
                self.networks[suffix] = net, model.sequence.moves(x, topology, variant)
        self.extra: Association | None = None
        self.visual: VisualControls | None = None
        if vision is not None:
            if not json.loads((vision / "fit.json").read_text())["vision"]:
                raise ValueError("Expected a fitted visual comparison")
            # Preserve exactly the same edge evidence when adding a new query descriptor.
            for name in ("edge.npz", "topology.npz"):
                if digest(vision / name) != digest(models / name):
                    raise ValueError("The visual comparison changed graph parameters")
            vectors = aligned(s, self.obs, cameras)
            self.visual = VisualControls(self.obs, vectors)
            y = Features(self.obs, motion, attachment, vectors)
            self.extra = Association(
                y,
                Estimator.load(vision / "direct.npz"),
                Estimator.load(vision / "head.npz"),
                {"association": self.main.graphs["association"]},
            )

    def scores(self, probe: Probe) -> ArrayMap:
        ranking = self.reference.score(probe.seed, probe.frame)
        if not self.ablations:
            ranking = {name: ranking[name] for name in ("cosine", "gallery10", "generic")}
        ranking.update(self.main.score(probe, controls=self.ablations))
        if self.sequences:
            x = self.main.features
            fields = x.query(probe)
            for name, (model, moves) in self.sequences.items():
                ranking[name] = model.scores(x, fields, moves, probe)
        if self.diffusion is not None:
            for suffix, (net, moves) in self.networks.items():
                results = self.diffusion.scores(net, moves, probe)
                ranking.update({k + suffix: v for k, v in results.items()})
        if self.extra is not None and self.visual is not None:
            if probe.dino is None:
                raise ValueError("Second-descriptor comparison requires off-grid features")
            if self.ablations:
                ranking.update(self.visual.score(probe.seed, probe.dino))
            out = self.extra.score(probe, controls=self.ablations)
            ranking.update(
                {k + "_dino": v for k, v in out.items() if k in ("direct", "association")}
            )
        return ranking


def score_case(
    sc: Scene,
    trial: Trial,
    rankings: ArrayMap,
    *,
    full: np.ndarray | None = None,
    exposed_ids: set[int] | None = None,
) -> Case:
    q = grade(sc, trial, rankings, full_views=full, exposed=exposed_ids)
    active = sc.obs.good.copy()
    active[trial.seed.t] = False
    for key, value in rankings.items():
        if key.startswith(("association", "sequence", *DIFFUSION_METHODS)) or key in (
            "single",
            "distance_only",
            "shifted",
            "permuted",
            "direct",
            "direct_dino",
        ):
            q["evidence_" + key] = evidence(value, active)
    return q


def store_private(path: Path, q: Case) -> None:
    path.parent.mkdir(exist_ok=True, parents=True, mode=0o700)
    tmp = path.with_suffix(f".{os.getpid()}.tmp.npz")
    with tmp.open("xb") as f:
        os.chmod(tmp, 0o600)
        np.savez_compressed(f, allow_pickle=False, **q)
    tmp.replace(path)


def score(
    s: str,
    layout: str,
    models: Path,
    run: Path,
    *,
    vision: Path | None = None,
    sequence: Path | None = None,
    diffusion: Path | None = None,
    full_baseline: bool = False,
) -> None:
    folder = run / f"{s}_{layout}"
    start = monotonic()
    settings = dict(
        models=bundle_digest(models),
        vision=bundle_digest(vision) if vision else None,
        diffusion=bundle_digest(diffusion) if diffusion else None,
        sequence={part: bundle_digest(sequence / part) for part in ("camera", "single")}
        if sequence
        else None,
        full_baseline=full_baseline,
    )
    print("Index", s, layout, flush=True)
    idx = Index(
        s,
        layout,
        models,
        vision=vision,
        sequence=sequence,
        diffusion=diffusion,
        full_baseline=full_baseline,
    )
    sc = Scene(s, LAYOUT[layout])
    for name in ("box", "cam", "conf", "feat", "col"):
        np.testing.assert_array_equal(getattr(idx.obs, name), getattr(sc.obs, name))
    full = sc if layout == "seven" else Scene(s, SEVEN)
    same_clock = min(sc.T, full.T)
    print("Indexed in", round(monotonic() - start, 1), "seconds", flush=True)
    seen = exposed()
    crowded: dict[int, np.ndarray] = {}
    missing = 0
    kept = 0
    for pid, frame, seed, vec in draws(s, vision=vision is not None):
        if seed.t >= same_clock:
            missing += 1
            continue
        rankings = idx.scores(Probe(seed, frame, vec))
        trial = Trial("draw", pid, seed, frame)
        q = score_case(sc, trial, rankings, full=full.truth(pid), exposed_ids=seen)
        forward.attach_forward(
            sc, trial, idx.reference.index.graph, idx.reference.index.appearance, q, check=True
        )
        if pid not in crowded:
            crowded[pid] = overlaps(sc, pid)
        q["overlap"] = crowded[pid]
        store_private(folder / f"{kept:04d}.npz", q)
        kept += 1
        if kept % 10 == 0:
            print("Scored", kept, round(monotonic() - start, 1), flush=True)
    if not kept:
        raise ValueError("No eligible rough initializations")
    data = dict(
        recording=s,
        layout=layout,
        queries=kept,
        excluded=missing,
        seconds=sc.T,
        common_seconds=same_clock,
        methods=list(rankings),
        settings=settings,
    )
    store_json(folder / "index.json", data)
    print(
        "Complete",
        s,
        layout,
        kept,
        "excluded",
        missing,
        "time",
        round(monotonic() - start, 1),
        flush=True,
    )


def load_cases(run: Path, s: str, layout: str) -> tuple[dict, list[Case]]:
    folder = run / f"{s}_{layout}"
    meta = json.loads((folder / "index.json").read_text())
    if meta["recording"] != s or meta["layout"] != layout:
        raise ValueError("Panel and files disagree")
    rows = []
    for i in range(meta["queries"]):
        with np.load(folder / f"{i:04d}.npz", allow_pickle=False) as source:
            rows.append(dict(source))
    return meta, rows


def fit_policy(run: Path, layout: str, out: Path) -> None:
    meta, rows = load_cases(run, "020", layout)
    frozen = json.loads((MODELS / "cutoffs.json").read_text())
    params = policy.fit(rows, meta["methods"], frozen)
    params.update(
        layout=layout, settings=meta["settings"], methods=meta["methods"], forward=forward.fit(rows)
    )
    store_json(out / f"{layout}.json", params)


def report_panel(run: Path, layout: str, params: dict, recordings: tuple[str, ...]) -> dict:
    rows = []
    panels = {}
    for s in recordings:
        meta, qs = load_cases(run, s, layout)
        if any(meta[k] != params[k] for k in ("layout", "settings", "methods")):
            raise ValueError("Scoring configuration differs from calibration")
        panels[s] = {k: meta[k] for k in ("queries", "excluded", "seconds", "common_seconds")}
        rows.extend(qs)
    cuts = params["cutoffs"]
    policy.apply(rows, cuts, params["confidence"])
    outcome = summarize(rows, cuts)
    for method, item in outcome.items():
        if "post_" + method in rows[0] or method == "gallery10":
            item["confidence"] = policy.audit(rows, method)
    pairs = {}
    for a, b in (
        ("generic", "gallery10"),
        ("generic_no_refresh", "no_refresh"),
        ("no_refresh", "gallery10"),
        ("association_generic", "association"),
        ("distance_only", "association"),
        ("association_generic", "distance_only"),
        ("shifted", "association"),
        ("permuted", "association"),
        ("direct", "association"),
        ("single", "sequence"),
        ("sequence_generic", "sequence"),
        ("sequence_permuted", "sequence"),
        ("diffusion", "listwise"),
        ("listwise", "trajectory"),
        ("sequence", "trajectory"),
        *(
            (method + suffix, method)
            for method in DIFFUSION_METHODS
            for suffix in ("_generic", "_permuted", "_no_remote")
        ),
        ("direct", "direct_dino"),
        ("association", "association_dino"),
    ):
        if a in outcome and b in outcome:
            pairs[f"{b}_minus_{a}"] = compare(rows, a, b)
    return dict(
        sessions=panels,
        methods=outcome,
        comparisons=pairs,
        later=forward.report(rows, {**cuts, **params["forward"]}),
    )


def summary_csv(path: Path, report: dict) -> None:
    table = []
    for name, row in report["methods"].items():
        data = row["all"]
        table.append(
            dict(
                method=name,
                **{
                    k: data[k]
                    for k in (
                        "queries",
                        "elapsed",
                        "visible",
                        "possible",
                        "top1",
                        "top3",
                        "top5",
                        "top1_pct",
                        "top3_pct",
                        "top5_pct",
                        "ceiling_pct",
                        "intact10_pct",
                        "verified10_pct",
                        "accepted",
                        "precision_pct",
                        "correct",
                        "wrong",
                        "rival",
                        "strict",
                        "strict_precision_pct",
                    )
                },
                coverage_pct=row["policy"]["coverage_pct"],
                matched_claims=row["matched"]["claims"],
                matched_correct=row["matched"]["correct"],
                matched_rival=row["matched"]["rival"],
                matched_max_rival=row["matched"]["longest_same_rival"],
                macro=row["participant"]["mean_pct"],
                delta_pp=row["paired"]["delta_pp"] if row["paired"] else None,
            )
        )
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)


def publish(run: Path, layout: str, policy_dir: Path, section: str, out: Path) -> None:
    params = json.loads((policy_dir / f"{layout}.json").read_text())
    selected = PANELS[section]
    panels = {section: selected}
    if len(selected) > 1:
        panels.update({s: (s,) for s in selected})
    out.mkdir(exist_ok=True, parents=True)
    for label, parts in panels.items():
        report = report_panel(run, layout, params, parts)
        name = f"{label}_{layout}"
        store_json(out / f"{name}.json", report)
        summary_csv(out / f"{name}.csv", report)
        for key in ("gallery10", "association", "association_dino", *DIFFUSION_METHODS):
            if key in report["methods"]:
                row = report["methods"][key]
                print(
                    name,
                    key,
                    row["all"]["top1_pct"],
                    row["all"]["intact10_pct"],
                    row["matched"]["rival"],
                    flush=True,
                )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, default=WORK / "study")
    ap.add_argument("--policy", type=Path, default=WORK / "policy")
    ap.add_argument("--layout", choices=tuple(LAYOUT), nargs="+", default=list(LAYOUT))
    cmd = ap.add_subparsers(dest="action", required=True)
    calc = cmd.add_parser("score")
    choices = [s for s in RECORDINGS if s not in SPLITS["fit"]]
    calc.add_argument("recordings", nargs="+", choices=choices)
    calc.add_argument("--models", type=Path, default=WORK / "association")
    calc.add_argument("--vision", type=Path)
    calc.add_argument("--sequence", type=Path)
    calc.add_argument("--diffusion", type=Path)
    calc.add_argument("--full-baseline", action="store_true")
    cmd.add_parser("calibrate")
    export = cmd.add_parser("report")
    export.add_argument("sections", nargs="+", choices=tuple(PANELS))
    export.add_argument("--out", type=Path, default=WORK / "reports")
    args = ap.parse_args()
    with threadpool_limits(limits=1):
        for layout in args.layout:
            if args.action == "score":
                for s in args.recordings:
                    score(
                        s,
                        layout,
                        args.models,
                        args.run,
                        vision=args.vision,
                        sequence=args.sequence,
                        diffusion=args.diffusion,
                        full_baseline=args.full_baseline,
                    )
            elif args.action == "calibrate":
                fit_policy(args.run, layout, args.policy)
            else:
                for section in args.sections:
                    publish(args.run, layout, args.policy, section, args.out)


if __name__ == "__main__":
    main()
