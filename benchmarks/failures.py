"""Decompose the longest wrong runs on exactly the same requests across detectors."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from mtmc.download import R
from mtmc.runtime import store_json
from mtmc.scene import SEVEN, Scene, iou

from .drift import worst
from .metrics import Case, decisions
from .policy import apply
from .study import PANELS, load_cases

METHODS = ("gallery10", "listwise", "association")
SENSORS = ("intel", "rtdetr")


def geometry(sc: Scene, q: Case, method: str, unmatched: np.ndarray) -> dict:
    """Describe unmatched claims against the same person's label in the selected camera."""
    pid = int(q["meta"][0])
    overlaps = []
    ratios = []
    counts: Counter[str] = Counter()
    for t in np.flatnonzero(unmatched):
        slot = int(q[method][2, t])
        if slot < 0 or sc.who[t, slot] != -1:
            raise ValueError("The saved claim disagrees with its measurement cache")
        cam = sc.obs.cam[t, slot]
        target = [b for p, c, b, _ in sc.labels[t] if p == pid and c == cam]
        if not target:
            counts["other_view" if q["truth"][1, t] else "no_label"] += 1
            continue
        counts["same_view"] += 1
        box = sc.obs.box[t, slot]
        (label,) = target
        overlap = float(iou(box[None], label[None])[0, 0])
        ratio = float(np.prod(box[2:] - box[:2]) / np.prod(label[2:] - label[:2]))
        overlaps.append(overlap)
        ratios.append(ratio)
    if counts.total() != int(unmatched.sum()):
        raise ValueError("Unmatched claim counts disagree")
    return dict(
        same_view=counts["same_view"],
        other_view=counts["other_view"],
        no_label=counts["no_label"],
        positive_overlap=sum(v > 0 for v in overlaps),
        iou_at_least_half=sum(v >= 0.5 for v in overlaps),
        median_iou=float(np.median(overlaps)) if overlaps else None,
        median_area_ratio=float(np.median(ratios)) if ratios else None,
    )


def describe(sc: Scene, q: Case, name: str, cut: float, period: slice) -> dict:
    include = np.zeros(sc.T, bool)
    include[period] = True
    active, visible, possible = q["truth"][:3]
    if not active[include].all():
        raise ValueError("The selected period includes the seed")
    selected = include & decisions(q, name, cut)
    rank = q[name][0]
    correct = selected & (rank == 1)
    rival = selected & (q["rival_" + name] >= 0)
    unmatched = selected & ~(correct | rival)
    return dict(
        visible=int((visible & include).sum()),
        possible=int((possible & include).sum()),
        top1=int(((rank == 1) & include).sum()),
        top5=int(((rank <= 5) & include).sum()),
        correct=int(correct.sum()),
        rival=int(rival.sum()),
        unmatched=int(unmatched.sum()),
        unknown=int((include & ~selected).sum()),
        geometry=geometry(sc, q, name, unmatched),
    )


def load(root: Path, panel: str, suffix: str) -> tuple[list[Case], dict[str, float]]:
    cfg = json.loads((root / ("policies" + suffix) / "seven.json").read_text())
    cuts = {name: cfg["cutoffs"][name]["balanced"] for name in METHODS}
    cohort = []
    for s in PANELS[panel]:
        meta, rows = load_cases(root / ("study" + suffix), s, "seven")
        if meta["settings"] != cfg["settings"]:
            raise ValueError("Mismatched model")
        apply(rows, METHODS, cfg["confidence"])
        cohort.extend(rows)
    return cohort, cuts


def report(root: Path, panel: str, cache: Path, alternate: Path) -> dict:
    data = {s: load(root, panel, "-rt" if s == "rtdetr" else "") for s in SENSORS}
    for a, b in zip(data["intel"][0], data["rtdetr"][0], strict=True):
        for k in ("recording", "box", "meta", "views"):
            np.testing.assert_array_equal(a[k], b[k])
        np.testing.assert_array_equal(a["truth"][[0, 1, 3]], b["truth"][[0, 1, 3]])
    scenes: dict[tuple[str, str], Scene] = {}
    results: dict = {}
    for sensor, (rows, cuts) in data.items():
        results[sensor] = {}
        for name, cut in cuts.items():
            result: dict = {}
            for key, same in (("wrong", False), ("same_rival", True)):
                found = worst(rows, name, cut, same)
                if found is None:
                    result[key] = None
                    continue
                q, period = found
                s = str(q["recording"])
                index = next(i for i, v in enumerate(rows) if v is q)
                evaluated = {}
                for k, (qs, levels) in data.items():
                    if (k, s) not in scenes:
                        scenes[k, s] = Scene(s, SEVEN, root=alternate if k == "rtdetr" else cache)
                    evaluated[k] = {
                        m: describe(scenes[k, s], qs[index], m, c, period)
                        for m, c in levels.items()
                    }
                result[key] = dict(
                    recording=s, seconds=int(period.stop - period.start), outcomes=evaluated
                )
            results[sensor][name] = result
    return results


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(".local"))
    p.add_argument("--cache", type=Path, default=R)
    p.add_argument("--alternate", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--panels", choices=tuple(PANELS), nargs="+", required=True)
    args = p.parse_args()
    out = args.out or args.root / "reports" / "failures"
    for label in args.panels:
        result = report(
            args.root,
            label,
            args.cache or args.root / "cache",
            args.alternate or args.root / "rtdetr",
        )
        store_json(out / f"{label}.json", result)
        print("Compared longest runs", label, flush=True)


if __name__ == "__main__":
    main()
