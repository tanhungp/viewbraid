"""Measure candidate availability before evaluating any identity-ranking model."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from mtmc.download import R
from mtmc.evaluate import pct
from mtmc.runtime import LAYOUT, WORK, store_json
from mtmc.scene import Scene

from .draw_features import draws
from .study import PANELS


def examine(s: str, layout: str, cache: Path, score: float = 0.35) -> Counter:
    cams = LAYOUT[layout]
    sc = Scene(s, cams, threshold=score, root=cache)
    m: Counter[str] = Counter()
    for t, labels in enumerate(sc.labels):
        any_target = {p for p, *_ in labels}
        identified = set(sc.who[t, sc.who[t] >= 0])
        m["labels"] += len(labels)
        m["detections"] += int(sc.obs.good[t].sum())
        m["matches"] += int((sc.who[t] >= 0).sum())
        m["targets"] += len(any_target)
        m["observed"] += len(identified)
        for cam in cams:
            ids = [p for p, c, *_ in labels if c == cam]
            mask = sc.obs.cam[t] == cam
            m[f"labels_c{cam}"] += len(ids)
            m[f"matches_c{cam}"] += int((sc.who[t, mask] >= 0).sum())
    for p, _, a, _ in draws(s, vision=False):
        if a.t >= sc.T:
            m["excluded"] += 1
            continue
        active = np.arange(sc.T) != a.t
        visible = sc.truth(p).any(1)
        m["queries"] += 1
        m["rough_visible"] += int((visible & active).sum())
        m["rough_possible"] += int(((sc.who == p).any(1) & active).sum())
    return m


def describe(m: Counter) -> dict:
    return dict(
        m,
        measurement_recall_pct=pct(m["matches"], m["labels"]),
        measurement_precision_pct=pct(m["matches"], m["detections"]),
        person_time_ceiling_pct=pct(m["observed"], m["targets"]),
        rough_ceiling_pct=pct(m["rough_possible"], m["rough_visible"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alternative", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=WORK / "detectors.json")
    parser.add_argument("--layout", nargs="+", choices=tuple(LAYOUT), default=list(LAYOUT))
    parser.add_argument("--panels", nargs="+", choices=tuple(PANELS), required=True)
    args = parser.parse_args()
    result = {}
    for label in args.panels:
        for layout in args.layout:
            panel = {}
            for name, root in (("released", R), ("rtdetr", args.alternative)):
                counts: Counter[str] = Counter()
                for s in PANELS[label]:
                    counts.update(examine(s, layout, root))
                panel[name] = describe(counts)
                print(label, layout, name, panel[name], flush=True)
            for k in ("labels", "targets", "queries", "rough_visible"):
                if panel["released"][k] != panel["rtdetr"][k]:
                    raise ValueError("Scene or label mismatch")
            result[f"{label}_{layout}"] = panel
    store_json(args.out, result)


if __name__ == "__main__":
    main()
